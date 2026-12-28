"""Descriptive XQuAD-TR check. Run inside the supplement or multilingual folder."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
q=pd.read_csv(root/'extra_xquad_per_question.csv.gz')
table=pd.read_csv(root/'D1_xquad_all_weights.csv')
assert len(q)==1190 and q.group.nunique()==48
g=pd.factorize(q.group)[0]
rng=np.random.default_rng(20261228)
w=rng.multinomial(48,[1/48]*48,size=10000)
rows=[]
for enc in ['E5','BGE']:
    d={}
    for name in ['whitespace','punct','turkish','prefix5','snowball']:
        b,a=[q[f'{name}|{enc}|{weight}#hit'].to_numpy().astype(int) for weight in (.5,.25)]
        for weight,y in ((.5,b),(.25,a)):
            t=table[(table.lexical==name)&(table.dense==enc)&(table.bm25_weight==weight)]
            assert len(t)==1 and abs(100*y.mean()-t.r1.iloc[0])<1e-8
        gains=int(sum(a>b))
        losses=int(sum(a<b))
        miss=int(sum(1-b))
        # Ratios are calculated on all questions, then on the same drawn articles across inputs.
        numer=w@np.bincount(g,weights=a-b)
        denom=w@np.bincount(g,weights=1-b)
        assert min(denom)>0
        d[name]=100*numer/denom
        l,h=np.percentile(d['whitespace']-d[name],[2.5,97.5])
        if name == "whitespace":
            baseline=100*(gains-losses)/miss
        rows.append(dict(encoder=enc,input=name,equal_hits=sum(b),lower_weight_hits=sum(a),equal_misses=miss,gained=gains,lost=losses,net=gains-losses,net_share_pct=100*(gains-losses)/miss,whitespace_minus_input_pp=baseline-100*(gains-losses)/miss,lo=l,hi=h))
df=pd.DataFrame(rows)
print(df[['encoder','input','equal_misses','net','net_share_pct','whitespace_minus_input_pp','lo','hi']].round(2).to_string(index=False))
if __name__=='__main__':
    df.to_csv(root/'ceiling_xquad_tr.csv',index=False)
