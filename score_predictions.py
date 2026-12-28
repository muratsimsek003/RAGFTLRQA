"""Optional. Run in the directory containing answers/, xdata/, and per_question.csv.gz."""
from pathlib import Path
import json,unicodedata,collections,hashlib
import numpy as np,pandas as pd
p=Path('.')
q=pd.read_csv(p/'per_question.csv.gz')
assert q.shape==(1190,1173) and not q.isnull().any().any()
languages=dict(de='German',ru='Russian',el='Greek',ar='Arabic',es='Spanish',ro='Romanian',en='English',tr='Turkish',hi='Hindi',vi='Vietnamese')
def score(a,b):
 x,y=a.split(),b.split()
 return (float(x==y), 2*sum((collections.Counter(x)&collections.Counter(y)).values())/(len(x)+len(y)) if x or y else 1.)
def clean(a):
 return ''.join(c if c=='_' or unicodedata.category(c)[0] in 'LMN' else ' ' for c in a)
SHA = {"de": "990b5d746746ed65ed4702ea5f35f99ffa4e2f1c390c07d003642acd937916f9", "ru": "208d5b1aa154c52b1b5c5eda16281e455e8fd198cdb9af3f469f0d6037d973bf", "el": "821cf0f88e73fa258fd2f548b19b6ec39f7025059e16f6f9fc8cd797c9c3663e", "ar": "abdabd7afed5c635d99cca0f3f0d0c9d9ed0bc77451e963c2e4e0638c29e486d", "es": "dcbae93ec3a9f4b9e78fd834a171d6f96c1a875e10e15b7530b7e4ef4971e37e", "ro": "94f8d54e93ad2b7dd2e76dd921a666b5b8eff2d4379df9f179c42b445f09643f", "en": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29", "tr": "92179a564774b7696100d144c1e10870d0a966b6fccbdd254a65b9d2ab1971cc", "hi": "df2cce3532b37e9beb8979704b5c9a4bf874358f105395a298b89427b43b9d24", "vi": "f619a1eb11fb42d3ab0834259e488a65f585447ef6154437bfb7199d85161a04"}
def load(l):
 assert hashlib.sha256(Path('xdata/xquad.'+l+'.json').read_bytes()).hexdigest()==SHA[l]
 return json.load(open('xdata/xquad.'+l+'.json'))['data']
orig=[b['context'] for a in load('en') for b in a['paragraphs']]
perm=np.argsort([hashlib.sha256(b.encode()).hexdigest() for b in orig]).argsort()
res=[]
for l,lang in languages.items():
 ref=[]; ps=[]
 for j,a in enumerate(load(l)):
  for b in a['paragraphs']:
   for r in b['qas']:
    i=len(ref);assert q.id[i]==r['id'] and q.article[i]==j and q.gold[i]==perm[len(ps)]
    ref.append(r['answers'][0]['text'].casefold())
   ps.append(b['context'])
 assert len(ref)==1190 and len(ps)==240
 pairs={(i,v) for c in q if c.startswith(l+'|') and c.endswith('#first') for i,v in enumerate(q[c])}|set(enumerate(q.gold))
 for reader in ['XLM-R','mDeBERTa']:
  arr=json.load(open(p/'answers'/f'answers_{reader}_{l}.json'))
  assert len(arr)==len(pairs) and {(i,v) for i,v,a in arr}==pairs
  for i,v,a in arr:
   pred=a.casefold();target=ref[i];em,f=score(clean(pred),clean(target));raw=score(pred,target)[1]
   res.append((l,reader,i,v,em,f,raw))
df=pd.DataFrame(res,columns=['code','reader','question','passage','EM','F1','F1_keep_punct'])
df.to_csv(p/'rebuilt_pair_scores.csv.gz',index=False)
print(len(df),'pairs aligned and scored')
