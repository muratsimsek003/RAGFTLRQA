"""Check the multilingual score tables, with no model downloads. Python 3, NumPy, pandas."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import pandas as pd
import numpy as np
root = Path(__file__).resolve().parent
q = pd.read_csv(root/'per_question.csv.gz')
scores = pd.read_csv(root/'pair_scores.csv.gz',float_precision='round_trip')
grid = pd.read_csv(root/'all_weights.csv')
contrasts = pd.read_csv(root/'contrasts.csv')
langs = dict(German='de',Russian='ru',Greek='el',Arabic='ar',Spanish='es',Romanian='ro',English='en',Turkish='tr',Hindi='hi',Vietnamese='vi')
assert q.shape==(1190,1173) and len(grid)==390 and len(contrasts)==1170
data = {}
for (code,r),g in scores.groupby(['code','reader']):
    a = np.full((len(q),240,3),np.nan)
    a[g.question,g.passage,:] = g[['F1','EM','F1_keep_punct']]
    data[code,r] = a
out = {}
for z in grid.itertuples():
    k = (z.language,z.text,z.dense,z.bm25_weight)
    code = langs[z.language]
    stem = f'{code}|{z.text}|{z.dense}|{z.bm25_weight}#'
    top = q[stem+'first'].to_numpy()
    hit = (top == q.gold.to_numpy()).astype(float)
    out['Recall@1','-',*k] = hit
    assert abs(100*hit.mean()-z.recall1)<1e-9
    for reader in ['XLM-R','mDeBERTa']:
        f,e,u = data[code,reader][np.arange(len(q)),top].T
        assert np.max(abs(q[stem+'f1_'+reader].to_numpy()-f))<.0000051
        for metric,x in [('F1',f),('EM',e),('F1_keep_punct',u)]:
            out[metric,reader,*k] = x
            if metric!='F1_keep_punct':
                target=grid.loc[z.Index,metric+'_'+reader]
                assert abs(100*x.mean()-target)<1e-9
article=q.article.to_numpy()
w=np.random.default_rng(20261228).multinomial(48,[1/48]*48,size=10000)
den=w@np.bincount(article)
sign=np.random.default_rng(20261229).choice([-1.,1.],size=(10000,48))
def stats(x):
    totals=np.bincount(article,weights=x)
    limits=np.percentile(100*(w@totals)/den,[2.5,97.5])
    p=(1+np.count_nonzero(abs(sign@totals)>=abs(totals.sum())-1e-9))/10001
    return np.array([100*x.mean(),*limits,p])
def compare(m,r,d,l,t,kind):
    def value(text,a):
        return out[m,r,l,text,d,a]
    def adv(text):
        return value(text,.25)-value(text,.5)
    if kind=='advantage': return adv(t)
    if kind=='interaction': return adv('whitespace')-adv(t)
    assert kind=='text at equal weight'
    return value(t,.5)-value('whitespace',.5)
for z in contrasts.itertuples():
    group = [z.language] if z.language in langs else list(langs)
    if z.language=='Mean without Turkish': group.remove('Turkish')
    if z.text=='snowball' and 'Vietnamese' in group: group.remove('Vietnamese')
    assert len(group)==z.languages
    delta=np.mean([compare(z.measure,z.reader,z.dense,l,z.text,z.kind) for l in group],axis=0)
    np.testing.assert_allclose(stats(delta),[z.est,z.lo,z.hi,z.p],atol=1e-8,rtol=0)
for _,g in contrasts.dropna(subset=['p_holm']).groupby(['reader','dense','measure','text']):
    g=g.sort_values('p')
    np.testing.assert_allclose(g.p_holm,np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*np.arange(len(g),0,-1))),atol=1e-10)
print('All 390 configurations and 1170 contrasts agree.')
print('Post hoc sensitivity, punctuation retained in answer scoring: estimate, 95% limits, p')
print(stats(np.mean([compare('F1_keep_punct','XLM-R','E5',l,'punct','interaction') for l in langs],axis=0)))
print('BM25 only: whitespace, punctuation, gain, 95% limits, p')
for l in langs:
    x,y=[out['Recall@1','-',l,t,'E5',1.] for t in ('whitespace','punct')]
    print(l,*(f'{v:.2f}' for v in [100*x.mean(),100*y.mean(),*stats(y-x)[:3]]))
