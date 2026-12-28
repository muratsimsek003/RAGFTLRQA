"""Generate absolute F1 and Recall@1 tables from all_weights.csv and verify the contrasts."""
import pandas as pd
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
df=pd.read_csv(p/'all_weights.csv')
c=pd.read_csv(p/'contrasts.csv')
langs=['Russian','German','Greek','Arabic','Turkish','English','Spanish','Romanian','Hindi','Vietnamese']
weights=[.50,.25]
rows=[]
latex=[r"""\begin{table}[H]
\caption{Absolute token F1 (\%) by language on XQuAD. Each panel uses one dense encoder. The column headings give the BM25 weight. Each cell averages the same 1190 questions in the indicated language.\label{tab:absolutefive}}
\begin{adjustwidth}{-\extralength}{0cm}
\small\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\fulllength}{lCCCCCCCC}
\toprule
& \multicolumn{4}{c}{\textbf{XLM-R}} & \multicolumn{4}{c}{\textbf{mDeBERTa}}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
& \multicolumn{2}{c}{Whitespace} & \multicolumn{2}{c}{Punctuation removed} & \multicolumn{2}{c}{Whitespace} & \multicolumn{2}{c}{Punctuation removed}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
\textbf{Language} & 0.50 & 0.25 & 0.50 & 0.25 & 0.50 & 0.25 & 0.50 & 0.25\\
\midrule"""]
for enc in ['E5','BGE']:
    latex.append(r'\multicolumn{9}{l}{\textbf{'+('E5' if enc=='E5' else 'BGE-M3')+r'}}\\')
    vals=[]
    for l in langs:
        sub=df[(df.dense==enc)&(df.language==l)]
        t=sub.set_index(['text','bm25_weight'])
        scores=[]
        for metric,reader,field in [('F1','XLM-R','F1_XLM-R'),('F1','mDeBERTa','F1_mDeBERTa'),('Recall@1','-','recall1')]:
            a,b,d,e=[float(t.loc[(token,w),field]) for token in ('whitespace','punct') for w in weights]
            z=c[(c.dense==enc)&(c.language==l)&(c.reader==reader)&(c.measure==metric)&(c.kind=='interaction')&(c.text=='punct')]
            assert len(z)==1 and abs((b-a)-(e-d)-z.iloc[0].est)<1e-9
            rows.append([enc,l,metric,reader,a,b,d,e,b-a,e-d,(b-a)-(e-d)])
            if metric=='F1': scores.extend([a,b,d,e])
        vals.append(scores)
        latex.append(l+' & '+' & '.join(f'{v:.2f}' for v in scores)+r'\\')
    latex.extend([r'\midrule',r'\textbf{Mean} & '+' & '.join(f'{v:.2f}' for v in np.mean(vals,axis=0))+r'\\'])
    if enc=='E5': latex.append(r'\midrule')
latex.append(r"""\bottomrule
\end{tabularx}
\end{adjustwidth}
\noindent{\footnotesize Each mean gives equal weight to each language. Figure~\ref{fig:languages} uses unrounded values from the first four columns of the E5 panel. All five weights, other inputs, exact match and Recall@1 are available in the supplement.}
\end{table}""")
(p/'absolute_scores.tex').write_text('\n'.join(latex)+'\n')
pd.DataFrame(rows,columns=['encoder','language','metric','reader','whitespace_050','whitespace_025','punct_050','punct_025','adv_whitespace','adv_punct','interaction']).to_csv(p/'absolute_scores.csv',index=False)
print('Verified all 60 language, metric and encoder combinations.')
