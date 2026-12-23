"""Statistics of the paper that go beyond the tables written by the notebook.

Usage:  python scripts/additional_statistics.py            (from the repository root)
Needs:  numpy pandas
Reads:  results/   Writes: results/additional_statistics.csv
No model and no question text is needed. All intervals are 95% percentile intervals from 10,000
bootstrap draws over document groups; p values come from two-sided sign-flip tests on document groups.
"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]/'results'
SEEDS = (13, 42, 123)
INPUTS = ['whitespace', 'punct', 'turkish', 'prefix5', 'snowball']

class Groups:
    """Bootstrap and sign-flip test over document groups."""
    def __init__(self, g, n=10000, seed=20261223):
        self.g, _ = pd.factorize(pd.Series(list(g))); self.G = self.g.max()+1
        self.W = np.random.default_rng(seed).multinomial(self.G, np.ones(self.G)/self.G, size=n).astype(float)
        self.den = self.W @ np.bincount(self.g)
    def draws(self, x): return (self.W @ np.bincount(self.g, x, self.G))/self.den
    def ci(self, x): return (float(np.mean(x)), *np.percentile(self.draws(x), [2.5, 97.5]))
    def p(self, x, n=10000, seed=20261224):
        t = np.bincount(self.g, x, self.G); s = np.random.default_rng(seed).choice([-1., 1.], size=(n, self.G))
        return (1 + (np.abs(s @ t) >= abs(t.sum())-1e-9).sum())/(n+1)

q = pd.read_csv(R/'test_per_question.csv.gz').copy(); part = pd.read_csv(R/'question_partitions.csv'); prof = pd.read_csv(R/'test_question_profile.csv.gz')
seen = pd.read_csv(R/'test_questions_in_earlier_collection.csv'); xq = pd.read_csv(R/'xquad_per_question.csv.gz'); cube = np.load(R/'rank_cubes.npz')
F1 = lambda s: 100*np.mean([q[f'{s}#f1_{k}'] for k in SEEDS], 0)
EM = lambda s: 100*np.mean([q[f'{s}#em{k}'] for k in SEEDS], 0)
HIT = lambda s: 100.*(q[f'{s}#rank'] == 1).to_numpy()
T, A = Groups(q.group), Groups(part.group); val = part.group[part.split == 'validation'].to_numpy(); V = Groups(val)
rows = []
def put(section, name, x, G=None, p=False):
    if G is None: rows.append((section, name, float(x), None, None, None)); return
    e, lo, hi = G.ci(x); rows.append((section, name, e, lo, hi, G.p(x) if p else None))

# 4.1 stability of the selection with E5
for l in ('whitespace', 'prefix5'):
    h = 100.*(cube[f'{l}__E5__val'][:, [0, 5, 10, 15, 20]] == 1); b = np.stack([V.draws(h[:, j]) for j in range(5)], 1)
    w = np.isclose(b, b.max(1, keepdims=True), atol=1e-9); alone = w.sum(1) == 1
    for j, a in enumerate((0, .25, .5, .75, 1)): put('4.1', f'{l}: weight {a} has the most hits alone (% of resamples)', 100*(w[:, j] & alone).mean())
    lead = [(h[val != g, 1]-h[val != g, 2]).sum()/100 for g in np.unique(val)]
    put('4.1', f'{l}: lead of 0.25 over 0.5 without one group, minimum (hits)', min(lead)); put('4.1', f'{l}: lead of 0.25 over 0.5 without one group, maximum (hits)', max(lead))

# 4.2 answers
sel, eq, pre = F1('raw|selected'), F1('raw|equal'), F1('clean|equal')
put('4.2', 'F1, selected minus equal, whitespace', sel-eq, T, True); put('4.2', 'EM, selected minus equal, whitespace', EM('raw|selected')-EM('raw|equal'), T)
for k in SEEDS: put('4.2', f'F1, selected minus equal, reader seed {k}', 100*(q[f'raw|selected#f1_{k}']-q[f'raw|equal#f1_{k}']).mean())
put('4.2', 'F1, selected minus BM25', sel-F1('raw|BM25'), T); put('4.2', 'F1, selected minus E5', sel-F1('E5'), T); put('4.2', 'F1, equal minus E5', eq-F1('E5'), T)

# 4.3 disagreement groups
for tag, nm in (('raw', 'whitespace'), ('clean', 'prefix5')):
    b, e = q[f'{tag}|BM25#rank'] == 1, q['E5#rank'] == 1; same = q[f'{tag}|BM25#first'] == q['E5#first']
    g = np.select([same, b & ~e, e & ~b], ['same first passage', 'only BM25 correct', 'only E5 correct'], 'different, both incorrect')
    ch = q[f'{tag}|equal#first'] != q[f'{tag}|selected#first']
    for k in ('same first passage', 'only BM25 correct', 'only E5 correct', 'different, both incorrect'):
        m = g == k; put('4.3', f'{nm}: {k}, questions', m.sum()); put('4.3', f'{nm}: {k}, changed first passage', ch[m].sum())
        for s in ('equal', 'selected'): put('4.3', f'{nm}: {k}, hits {s}', HIT(f'{tag}|{s}')[m].sum()/100); put('4.3', f'{nm}: {k}, F1 {s}', F1(f'{tag}|{s}')[m].mean())
for k, v in prof.groupby('overlap_bin').raw_f1gain.mean().items(): put('4.3', f'F1 gain, {k.lower()} lexical overlap', v)

# 4.4 BM25 alone on all questions
base = 100.*(cube['whitespace__E5__all'][:, 4] == 1); keep = ~part.group.isin(part.group.value_counts().index[:10]).to_numpy()
for l in INPUTS:
    r = cube[f'{l}__E5__all'][:, 4]; h = 100.*(r == 1); put('4.4', f'BM25 alone, all questions, {l}, Recall@1', h.mean()); put('4.4', f'BM25 alone, all questions, {l}, Recall@5', 100*(r <= 5).mean())
    if l != 'whitespace': put('4.4', f'BM25 alone, all questions, {l} minus whitespace', h-base, A); put('4.4', f'BM25 alone, {l} minus whitespace, without the ten largest groups', (h-base)[keep].mean())

# 4.5 weight 0.25 minus weight 0.5, and the interaction with the BM25 input
adv = {}
for d in ('E5', 'BGE'):
    for l in INPUTS:
        h = 100.*(cube[f'{l}__{d}__test'] == 1); adv[l, d] = h[:, 5]-h[:, 10]; put('4.5', f'{d}, {l}: BM25 alone minus dense alone', h[:, 20].mean()-h[:, 0].mean()); put('4.5', f'{d}, {l}: weight 0.25 minus 0.5', adv[l, d], T, True)
    for l in INPUTS[1:]: put('4.5', f'{d}: interaction, whitespace minus {l}', adv['whitespace', d]-adv[l, d], T, True)
full = {l: 100.*(cube[f'{l}__E5__all'][:, 1] == 1)-100.*(cube[f'{l}__E5__all'][:, 2] == 1) for l in INPUTS}
for l in INPUTS: put('4.5', f'E5, {l}, all questions: weight 0.25 minus 0.5', full[l], A)
for l in INPUTS[1:]: put('4.5', f'E5, all questions: interaction, whitespace minus {l}', full['whitespace']-full[l], A, True)

# 4.7 direct comparisons between steps
for nm, x in (('F1, prefix equal minus whitespace equal', pre-eq), ('F1, prefix equal minus whitespace selected', pre-sel), ('R@1, prefix equal minus whitespace selected', HIT('clean|equal')-HIT('raw|selected')),
              ('F1, prefix BM25 alone minus whitespace selected', F1('clean|BM25')-sel), ('F1, prefix BM25 alone minus whitespace equal', F1('clean|BM25')-eq), ('F1, prefix, three passages minus one', F1('clean|selected top-3')-pre),
              ('F1, prefix, five passages minus three', F1('clean|selected top-5')-F1('clean|selected top-3')), ('F1, prefix, reranked minus equal', F1('clean|rerank')-pre), ('R@1, prefix, reranked minus equal', HIT('clean|rerank')-HIT('clean|equal')),
              ('F1, reranked, whitespace minus prefix', F1('raw|rerank')-F1('clean|rerank'))): put('4.7', nm, x, T, True)
put('5.3', 'prefix: BM25 or E5 ranks the annotated passage first (%)', 100*((HIT('clean|BM25') > 0) | (HIT('E5') > 0)).mean())

# 4.8 sensitivity
g = q.group.to_numpy(); new = ~seen.set_index('id').passage_seen.loc[q.id].to_numpy(); N = Groups(g[new]); put('4.8', 'test questions on passages new to this study', new.sum()); put('4.8', 'test questions seen in the earlier collection', seen.question_seen.sum())
for nm, x in (('tuned weight', sel-eq), ('truncation', pre-eq)):
    loo = [x[g != k].mean() for k in np.unique(g)]; put('4.8', f'F1, {nm}, leave one group out, minimum', min(loo)); put('4.8', f'F1, {nm}, leave one group out, maximum', max(loo))
    m = np.bincount(T.g, x, T.G)/np.bincount(T.g); lo, hi = np.percentile(T.W @ m/T.G, [2.5, 97.5]); rows.append(('4.8', f'F1, {nm}, equal weight per group', m.mean(), lo, hi, None))
    put('4.8', f'F1, {nm}, groups improved', (m > 1e-9).sum()); put('4.8', f'F1, {nm}, groups lowered', (m < -1e-9).sum()); put('4.8', f'F1, {nm}, new passages only', x[new], N)

# 4.9 XQuAD-TR
X = Groups(xq.group)
for l in INPUTS[1:]: put('4.9', f'XQuAD-TR, BM25 alone, {l} minus whitespace', 100.*(xq[f'{l}|bm25']-xq['whitespace|bm25']).to_numpy(), X)
put('4.9', 'XQuAD-TR F1, tuned minus equal, whitespace', 100*(xq['whitespace|selected|f1']-xq['whitespace|equal|f1']).to_numpy(), X); put('4.9', 'XQuAD-TR F1, prefix equal minus whitespace equal', 100*(xq['prefix5|equal|f1']-xq['whitespace|equal|f1']).to_numpy(), X)

out = pd.DataFrame(rows, columns=['section', 'statistic', 'estimate', 'ci_low', 'ci_high', 'p']); out.round(4).to_csv(R/'additional_statistics.csv', index=False)
pd.set_option('display.width', 200, 'display.max_colwidth', 90); print(out.round(3).to_string(index=False, na_rep=''))
