from pathlib import Path
import pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9.6,'text.color':'#1d2933','axes.labelcolor':'#1d2933','xtick.color':'#384550'})
c=pd.read_csv(Path(__file__).resolve().with_name('contrasts.csv')).query("measure=='F1' and reader=='XLM-R' and dense=='E5'")
d=c.query("kind=='interaction' and text=='punct'").set_index('language')
a=c[c.kind=='advantage'].pivot(index='language',columns='text',values='est')
labels=list(d[d.languages==1].sort_values('est',ascending=False).index)+['Mean of ten','Mean without Turkish']
navy='#17466c';teal='#006f68'
fig=plt.figure(figsize=(8.65,4.85))
ax=fig.add_axes([.414,.148,.304,.754])
ax.set(xlim=(-1.05,7.65),ylim=(-.6,12.84),xticks=[-1,0,2,4,6],yticks=[])
ax.tick_params(length=0,pad=4,labelsize=9)
ax.spines[:].set_visible(False)
ax.vlines([2,4,6],-.52,11.6,color='#d7dfe4',lw=.65)
ax.vlines(0,-.52,11.6,color='#576570',lw=1,linestyle='dashed')
def put(x,y,t,h='center',**kw):
 ax.text(x,y,t,ha=h,va='center',transform=ax.get_yaxis_transform(),clip_on=False,**kw)
for x,t in [(-1.31,'Language'),(-.665,'Whitespace'),(-.26,'Punctuation\nremoved'),(.5,'Interaction (F1 points)'),(1.29,'Estimate [95% CI]'),(1.768,'Holm p')]:
 put(x,12.36,t,'left' if x<-1 else 'center',weight='bold',size=8.8)
for y in [11.62,1.68,-.58]:
 ax.plot([-1.32,1.88],[y,y],transform=ax.get_yaxis_transform(),color='#738999',lw=.85,clip_on=False)
for i,l in enumerate(labels):
 z=d.loc[l]; y=11.1-i-(.32 if i>=10 else 0)
 color=teal if i>=10 else navy
 kw=dict(color=color,weight='bold' if i>=10 else 'normal')
 put(-1.31,y,{'Mean of ten':'All ten','Mean without Turkish':'Excl. Turkish'}.get(l,l),'left',**kw)
 for t,x in [('whitespace',-.665),('punct',-.26)]:
  put(x,y,f'{a.loc[l,t]:.2f}',**kw)
 ax.plot([z.lo,z.hi],[y,y],lw=1.6,color=color)
 ax.plot(z.est,y,marker='D' if i>=10 else 'o',ms=5.8,color=color)
 put(1.29,y,f'{z.est:.2f} [{z.lo:.2f}, {z.hi:.2f}]'.replace('-','−'),size=9.1,**kw)
 put(1.768,y,('—' if i>=10 else f'{z.p_holm:.3f}'),size=9.15,**kw)
fig.text(.565,.038,'Decrease in the benefit of lowering the BM25 weight',ha='center',size=9.6)
fig.savefig(Path(__file__).resolve().with_name('fig_languages.pdf'),bbox_inches='tight',pad_inches=.06)
