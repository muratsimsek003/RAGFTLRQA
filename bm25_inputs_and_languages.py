"""BM25 alone: five ways of preparing the text (Table 6) and ten XQuAD languages (Table A3). Runs on a CPU.

Usage:  python bm25_inputs_and_languages.py [data folder]
Needs:  numpy pandas scipy rank-bm25==0.2.2 snowballstemmer
Missing files are downloaded to the data folder (default: data/) from
        https://github.com/TQuad/turkish-nlp-qa-dataset  and  https://github.com/google-deepmind/xquad
Reads the document groups from question_partitions.csv. Writes xquad_languages_bm25.csv beside it.
"""
import hashlib, json, re, sys, unicodedata, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, snowballstemmer
from rank_bm25 import BM25Okapi

HERE = Path(__file__).resolve().parent
R = next(p for p in (HERE.parent/'results', HERE/'results', HERE) if (p/'question_partitions.csv').exists())   # results/ or the folder of this script
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else 'data'); DATA.mkdir(parents=True, exist_ok=True)
TQUAD = 'https://raw.githubusercontent.com/TQuad/turkish-nlp-qa-dataset/master/'; XQUAD = 'https://raw.githubusercontent.com/google-deepmind/xquad/master/'
SHA = {'train-v0.1.json': 'a1033c237665c680cdf1e2071b39c9c1ca3d4287e2de460530abe519c5f70ddc', 'dev-v0.1.json': '1a42c8b00222db18331cbaa5b20d3f21c29196c46892e9602cc9a2a9b6b819b2'}
norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().casefold()); sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
lower_tr = lambda s: s.replace('İ', 'i').replace('I', 'ı').lower()
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?"); words = lambda s: [re.split(r"['’]", w)[0] for w in WORD.findall(lower_tr(s))]; stem = snowballstemmer.stemmer('turkish')
INPUTS = {'Whitespace split': lambda s: norm(s).split(), 'Punctuation removed': lambda s: re.findall(r'\w+', norm(s)), 'Turkish casing, suffix cut': words,
          'Five-character prefix': lambda s: [w[:5] for w in words(s)], 'Snowball stemmer': lambda s: stem.stemWords(words(s))}
# For ten languages: combining marks (needed for Hindi) stay inside words.
no_punct = lambda s: ''.join(c if unicodedata.category(c)[0] in 'LMN' or c == '_' else ' ' for c in norm(s)).split()

def rows(name, base):
    f = DATA/name
    if not f.exists(): urllib.request.urlretrieve(base+name, f)
    if name in SHA and hashlib.sha256(f.read_bytes()).hexdigest() != SHA[name]: raise SystemExit(f'{f} differs from the file used in the paper')
    return [(a['title'], p['context'], q['question'], q['answers'][0]['text']) for a in json.loads(f.read_text(encoding='utf-8'))['data'] for p in a['paragraphs'] for q in p['qas']]

def ranks(tok, passages, questions, gold):
    """Rank of the annotated passage under rank_bm25.BM25Okapi; ties are ordered by passage digest."""
    b = BM25Okapi([tok(p) for p in passages]); V = {w: i for i, w in enumerate(b.idf)}; r, c, v = [], [], []
    for i, f in enumerate(b.doc_freqs):
        for w, tf in f.items(): r.append(i); c.append(V[w]); v.append(b.idf[w]*tf*(b.k1+1)/(tf+b.k1*(1-b.b+b.b*b.doc_len[i]/b.avgdl)))
    M = sp.csr_matrix((v, (r, c)), shape=(len(passages), len(V))); out = []
    for s in range(0, len(questions), 500):
        pairs = np.array([(i, V[w]) for i, x in enumerate(questions[s:s+500]) for w in tok(x) if w in V]).reshape(-1, 2); g = gold[s:s+500]
        S = (sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(g), len(V))) @ M.T).toarray().astype('float32'); gs = S[np.arange(len(g)), g][:, None]
        out.append(1 + (S > gs).sum(1) + ((S == gs) & (np.arange(len(passages)) < g[:, None])).sum(1))
    return np.concatenate(out)

def interval(x, groups):
    g, _ = pd.factorize(pd.Series(groups)); G = g.max()+1; W = np.random.default_rng(20261223).multinomial(G, np.ones(G)/G, size=10000)
    return (x.mean(), *np.percentile(W @ np.bincount(g, x)/(W @ np.bincount(g)), [2.5, 97.5]))

def table(df, inputs):
    P = sorted(df.context.unique(), key=sha); gold = df.context.map({p: i for i, p in enumerate(P)}).to_numpy(); base, out = None, []
    for name, tok in inputs.items():
        r = ranks(tok, P, df.question.tolist(), gold); h = 100.*(r == 1); base = h if base is None else base; out.append((name, h.mean(), 100*(r <= 5).mean(), *interval(h-base, df.group)))
    return pd.DataFrame(out, columns=['input', 'R@1', 'R@5', 'gain', 'gain_low', 'gain_high']), len(P)

if __name__ == '__main__':
    raw = [(f'{part}-{i:05d}', *r) for part in ('train', 'dev') for i, r in enumerate(rows(f'{part}-v0.1.json', TQUAD))]
    df = pd.DataFrame(raw, columns=['id', 'title', 'context', 'question', 'answer']); df = df[~pd.Series([(norm(a), norm(b), norm(c)) for a, b, c in zip(df.context, df.question, df.answer)]).duplicated().to_numpy()]
    part = pd.read_csv(R/'question_partitions.csv').set_index('id'); assert list(df.id) == list(part.index) and [sha(c) for c in df.context] == list(part.passage_sha256), 'the questions differ from question_partitions.csv'
    df['group'] = part.group.loc[df.id].to_numpy(); t, n = table(df, INPUTS); print(f'TQuAD: {len(df)} questions, {n} passages, {df.group.nunique()} document groups\n{t.round(2).to_string(index=False)}')
    X = lambda l: pd.DataFrame(rows(f'xquad.{l}.json', XQUAD), columns=['group', 'context', 'question', 'answer']); t, n = table(X('tr'), INPUTS); print(f'\nXQuAD-TR: 1190 questions, {n} passages\n{t.round(2).to_string(index=False)}')
    out = []
    for l in ('en', 'es', 'ro', 'de', 'el', 'ru', 'tr', 'ar', 'hi', 'vi'):
        x = X(l); t, n = table(x, {'whitespace': INPUTS['Whitespace split'], 'no_punct': no_punct}); out.append((l, len(x), n, t['R@1'][0], t['R@1'][1], *t.loc[1, ['gain', 'gain_low', 'gain_high']]))
    L = pd.DataFrame(out, columns=['lang', 'questions', 'passages', 'whitespace', 'no_punct', 'gain', 'lo', 'hi']); L.to_csv(R/'xquad_languages_bm25.csv', index=False); print(f'\nXQuAD, ten languages\n{L.round(2).to_string(index=False)}')
