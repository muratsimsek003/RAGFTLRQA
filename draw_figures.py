"""Figures 2-5 of the paper, drawn from the result files.

Usage:  python additional_statistics.py && python draw_figures.py [output folder]
Needs:  numpy pandas matplotlib
Figure 1 is a TikZ diagram and belongs to the LaTeX source of the paper.
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
R = next(p for p in (HERE.parent/'results', HERE/'results', HERE) if (p/'question_partitions.csv').exists())   # results/ or the folder of this script
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'figures'); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left', 'axes.axisbelow': True})
BLUE, ORANGE, GREY, GREEN, PURPLE = '#0B5FA5', '#B4500B', '#6B6B6B', '#2E8B77', '#7A4FA3'
INPUTS = ['whitespace', 'punct', 'turkish', 'prefix5', 'snowball']; NAMES = ['Whitespace split', 'Punctuation\nremoved', 'Turkish casing,\nsuffix cut', 'Five-character\nprefix', 'Snowball\nstemmer']
S = pd.read_csv(R/'additional_statistics.csv').set_index('statistic'); B = pd.read_csv(R/'B_tokenizer_by_encoder.csv'); C = pd.read_csv(R/'C_learning_curve.csv')
cube = np.load(R/'rank_cubes.npz'); q = pd.read_csv(R/'test_per_question.csv.gz', usecols=['group'])
SERIES = (('whitespace', 'Whitespace split', ORANGE, 's', '--'), ('prefix5', 'Five-character prefix', BLUE, 'o', '-'))
grid = lambda a, axis: a.grid(axis=axis, color='#E6E6E6', lw=.6)
def letters(axes, dx=-.08):
    for a, l in zip(axes, 'abc'): a.text(dx, 1.03, l, transform=a.transAxes, fontsize=10, fontweight='bold', ha='right', va='bottom')
def save(fig, name): fig.savefig(OUT/name); plt.close(fig); print('wrote', OUT/name)

# Figure 2: disagreement groups
KEYS = [('same first passage', 'Same first passage'), ('only BM25 correct', 'Only BM25 correct'), ('only E5 correct', 'Only E5 correct'), ('different, both incorrect', 'Different, both wrong')]
fig, ax = plt.subplots(1, 2, figsize=(5.3, 2.3), sharey=True, layout='constrained'); y = np.arange(4)[::-1]; n = [S.estimate[f'whitespace: {k}, questions'] for k, _ in KEYS]
for a, what, label in zip(ax, ('hits', 'F1'), ('Annotated passage first (%)', 'Mean answer F1')):
    for yi, ni, (k, _) in zip(y, n, KEYS):
        e, s = (S.estimate[f'whitespace: {k}, {what} {w}']*(100/ni if what == 'hits' else 1) for w in ('equal', 'selected'))
        a.plot([e, s], [yi, yi], color='#9A9A9A', lw=1.4, zorder=1); a.scatter(e, yi, s=46, facecolor='white', edgecolor=ORANGE, lw=1.4, zorder=2, label='Equal weighting' if yi == 3 else None); a.scatter(s, yi, s=17, color=BLUE, marker='D', zorder=3, label='Selected weight' if yi == 3 else None)
        a.annotate(f'{s-e:+.1f}'.replace('-', '\u2212') if abs(s-e) > 1e-9 else '0.0', ((e+s)/2, yi), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7.5)
    a.set_xlabel(label); a.set_xlim(0, 100); grid(a, 'x')
ax[0].set_yticks(y, [f'{t}\n(n = {int(k)})' for k, (_, t) in zip(n, KEYS)]); ax[0].set_ylim(-.5, 3.6); fig.legend(*ax[0].get_legend_handles_labels(), loc='outside upper center', ncols=2); letters(ax); save(fig, 'fig_disagreement.pdf')

# Figure 3: five BM25 inputs, two encoders
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.85), sharey=True, layout='constrained'); y = np.arange(5)[::-1]
for a, d, title in zip(ax, ('E5', 'BGE'), ('E5', 'BGE-M3')):
    b = B[B.dense == d].set_index('lexical').loc[INPUTS]; first = d == 'E5'
    a.scatter(b.bm25, y, s=24, color=GREY, marker='s', label='BM25 alone' if first else None); a.scatter(b.equal, y, s=46, facecolor='white', edgecolor=ORANGE, lw=1.4, label='Equal weighting' if first else None)
    a.scatter(b.selected, y, s=17, color=BLUE, marker='D', zorder=3, label='Selected weight' if first else None); a.axvline(b.dense_r1.iloc[0], color='#8A8A8A', lw=.9, ls=(0, (4, 3)), zorder=0, label='Dense encoder alone' if first else None)
    a.set_title(title); a.set_xlabel('Test Recall@1 (%)'); a.set_xlim(45, 62); a.set_xticks([46, 50, 54, 58, 62]); grid(a, 'x')
def advantage(d, prefix='F1, '): s = S.loc[[f'{prefix}{d}, {l}: weight 0.25 minus 0.5' for l in INPUTS]]; return s.estimate.to_numpy(), s.ci_low.to_numpy(), s.ci_high.to_numpy()
for d, dy, m, c, name in (('E5', .15, 'D', BLUE, 'With E5'), ('BGE', -.15, 'o', GREEN, 'With BGE-M3')):
    e, lo, hi = advantage(d); ax[2].errorbar(e, y+dy, xerr=[e-lo, hi-e], fmt=m, color=c, ms=4, lw=1.2, capsize=2, label=name)
ax[2].axvline(0, color='#8A8A8A', lw=.9); ax[2].set_xlim(-3.2, 5.6); ax[2].set_xticks([-2, 0, 2, 4]); ax[2].set_xlabel('F1, 0.25 minus 0.5 (points)'); ax[2].set_title('Advantage of weight 0.25'); grid(ax[2], 'x'); ax[0].set_yticks(y, NAMES); ax[0].set_ylim(-.5, 4.5)
h = [a.get_legend_handles_labels() for a in (ax[0], ax[2])]; fig.legend(h[0][0]+h[1][0], h[0][1]+h[1][1], loc='outside lower center', ncols=6, columnspacing=1.2, handletextpad=.4); letters(ax); save(fig, 'fig_inputs.pdf')

# Figure 4: weight curves, and advantage of the dense-leaning weight against BM25 strength
g, _ = pd.factorize(q.group); W = np.random.default_rng(20261223).multinomial(g.max()+1, np.ones(g.max()+1)/(g.max()+1), size=10000); den = W @ np.bincount(g)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), layout='constrained'); x = cube['grid21']
for l, name, c, m, ls in SERIES:
    hit = 100.*(cube[f'{l}__E5__test'] == 1); ci = np.array([np.percentile(W @ np.bincount(g, hit[:, j])/den, [2.5, 97.5]) for j in range(21)])
    ax[0].fill_between(x, ci[:, 0], ci[:, 1], color=c, alpha=.12, lw=0); ax[0].plot(x, hit.mean(0), color=c, marker=m, ms=3.2, lw=1.2, ls=ls, label=name)
ax[0].set_xlabel('BM25 weight'); ax[0].set_ylabel('Test Recall@1 (%)'); ax[0].set_ylim(40, 74); ax[0].set_yticks([40, 50, 60, 70]); ax[0].legend(loc='upper right', labelspacing=.3); grid(ax[0], 'y')
for d, name, c, m, prefix in (('E5', 'TQuAD, E5', BLUE, 'o', ''), ('BGE', 'TQuAD, BGE-M3', GREEN, 's', ''), ('E5', 'XQuAD-TR, E5', PURPLE, '^', 'XQuAD-TR, '), ('BGE', 'XQuAD-TR, BGE-M3', ORANGE, 'v', 'XQuAD-TR, ')):
    e, lo, hi = advantage(d, prefix+'F1, '); gap = [S.estimate[f'{prefix}{d}, {l}: BM25 alone minus dense alone'] for l in INPUTS]; ax[1].errorbar(gap, e, yerr=[e-lo, hi-e], fmt=m, color=c, ms=4.2, lw=.9, capsize=1.5, label=name)
ax[1].axhline(0, color='#8A8A8A', lw=.8, zorder=0); ax[1].axvline(0, color='#8A8A8A', lw=.8, ls=(0, (4, 3)), zorder=0); ax[1].set_xlim(-19.5, 8.5); ax[1].set_ylim(-5.4, 6.6); ax[1].set_yticks([-4, -2, 0, 2, 4, 6]); grid(ax[1], 'y'); ax[1].legend(loc='lower left', borderaxespad=.2, labelspacing=.3)
ax[1].set_xlabel('BM25 alone minus dense encoder alone\n(Recall@1, points)'); ax[1].set_ylabel('F1, 0.25 minus 0.5\n(points)'); letters(ax, -.12); save(fig, 'fig_alpha.pdf')

# Figure 5: label budget
fig, ax = plt.subplots(1, 2, figsize=(5.3, 2.6), layout='constrained')
for l, name, c, m, ls in SERIES:
    t = C[C.lexical == l]; ax[0].fill_between(t.questions, t.lo, t.hi, color=c, alpha=.13, lw=0); ax[0].plot(t.questions, t.gain, color=c, marker=m, ms=3.8, lw=1.3, ls=ls, label=name); ax[1].plot(t.questions, t.harm, color=c, marker=m, ms=3.8, lw=1.3, ls=ls)
ax[0].axhline(0, color=GREY, lw=.8, zorder=0); ax[0].set_ylabel('Recall@1 gain over\nequal weighting (points)'); ax[1].set_ylabel('Draws with lower\nRecall@1 (%)'); ax[1].set_ylim(-2, 60)
for a in ax: a.set_xscale('log'); a.set_xticks([40, 150, 600, 2500], ['40', '150', '600', '2500']); a.minorticks_off(); a.set_xlabel('Labeled questions'); grid(a, 'y')
fig.legend(loc='outside upper center', ncols=2); letters(ax, -.2); save(fig, 'fig_budget.pdf')
