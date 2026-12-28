"""Compare XQuAD English with official SQuAD files. Python 3, standard library."""
import argparse,csv,hashlib,json,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
urls={k:'https://rajpurkar.github.io/SQuAD-explorer/dataset/'+k for k in
      ('dev-v1.1.json','train-v1.1.json','dev-v2.0.json','train-v2.0.json')}
urls['xquad.en.json']='https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.en.json'
def collect(blob):
    articles=json.loads(blob)['data']
    p=[p for a in articles for p in a['paragraphs']]
    questions=[q for b in p for q in b['qas']]
    return ({a['title'] for a in articles},{b['context'] for b in p},
            {q['id'] for q in questions},{q['question'] for q in questions},
            {(b['context'],q['id']) for b in p for q in b['qas']})
def run(cache):
    cache.mkdir(exist_ok=True,parents=True)
    def get(name):
        f=cache/name
        if not f.is_file():
            with urllib.request.urlopen(urls[name],timeout=120) as response:
                f.write_bytes(response.read())
        return f.read_bytes()
    x=get('xquad.en.json')
    xsets=collect(x)
    assert [len(v) for v in xsets[:3]]==[48,240,1190]
    fields=['titles','passages','ids','question_texts','passage_id_pairs']
    rows=[]
    for k,url in urls.items():
        blob=get(k)
        counts={name:len(a&b) for name,a,b in zip(fields,xsets,collect(blob))}
        print(k,counts)
        rows.append(dict(file=k,**counts,sha256=hashlib.sha256(blob).hexdigest(),source=url))
    with (root/'split_overlap.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=root/'downloaded_splits')
    run(p.parse_args().cache)
