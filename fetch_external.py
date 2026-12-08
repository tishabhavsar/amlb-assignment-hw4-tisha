"""fetch_external.py -- (online, run once) builds external.parquet from SEC EDGAR. NOT needed to reproduce the tables.

For every one of the 197 companies it picks ONE document that was public at the relevant date:
  * established stocks : the latest 10-K / 20-F filed on or before 2026-03-02;
  * 2025H2 / 2026 IPOs: the latest S-1 / F-1 (or amendment) filed strictly before the IPO date
                         (confidential DRS filings are never used: they were not public).
It keeps ~14,000 characters of the business description, the SIC code printed in that filing's own SGML header
(so it is the code as of filing, not today's), and the mean of bge-base-en-v1.5 embeddings of four 300-word chunks.

Usage: SEC_USER_AGENT="Your Name your.email@example.com" python fetch_external.py [out.parquet]
"""
import os, re, sys, json, time, html, hashlib
os.environ.setdefault('USE_TF', '0'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np, pandas as pd, requests, torch
from transformers import AutoTokenizer, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
UA = os.environ['SEC_USER_AGENT']
CACHE = os.environ.get('SEC_CACHE', '/tmp/sec_cache'); os.makedirs(CACHE, exist_ok=True)
CUT = '2026-03-02'
MODEL, REV = 'BAAI/bge-base-en-v1.5', '70e8c52057794ed37381f7da00a03097927500a7'
PRO = {'S-1', 'S-1/A', 'F-1', 'F-1/A', '424B4', '424B1', '424B3', '10-12G', '10-12G/A', 'F-4', 'S-11', 'S-11/A'}
ANN = {'10-K', '10-K405', '20-F', '40-F', '10-KT'}
_last = [0.0]


def get(url, cache=True):
    p = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest())
    if cache and os.path.exists(p): return open(p, encoding='utf-8', errors='ignore').read()
    for k in range(4):
        time.sleep(max(0, 0.2 - (time.time() - _last[0])))      # <= 5 requests / second
        _last[0] = time.time()
        r = requests.get(url, headers={'User-Agent': UA}, timeout=40)
        if r.status_code == 200:
            if cache: open(p, 'wb').write(r.content)
            return r.content.decode('utf-8', 'ignore')
        if r.status_code == 404: return None
        time.sleep(5 * (k + 1))
    return None


def clean(t):
    t = re.sub(r'(?is)<(script|style|head)[^>]*>.*?</\1>', '', t)
    t = re.sub(r'(?is)<ix:header>.*?</ix:header>', '', t)
    t = re.sub(r'(?i)<\s*(br|/p|/div|/tr|/h\d|/li)[^>]*>', '\n', t)
    t = html.unescape(re.sub(r'(?s)<[^>]+>', ' ', t)).replace('\xa0', ' ')
    t = re.sub(r'[\.…_\-–—]{4,}', ' ', t)
    return re.sub(r'\n\s*\n+', '\n', re.sub(r'[ \t]+', ' ', t))


PAT = re.compile(r'(?i)(item\s*1\.?\s*[\-–—:]?\s*business|prospectus\s+summary|our\s+company|business\s+overview|\boverview\b|about\s+us|our\s+business)')


def extract(t):
    for m in PAT.finditer(t):
        seg = t[m.start():m.start() + 3500]
        if len(re.findall(r'[a-z]{2}[\.\)] [A-Z]', seg)) >= 12 and len(re.findall(r'\d', seg)) / len(seg) < 0.06:
            return t[m.start():m.start() + 14000], True
    return t[int(len(t) * .05):int(len(t) * .05) + 14000], False


def document(base, primary):
    raw = get(base + primary, cache=False)
    t = clean(raw) if raw else ''
    if len(t) < 60000:   # primary file is only a fee exhibit / wrapper: take the largest .htm of the filing
        idx = get(base + 'index.json')
        if idx:
            items = [i for i in json.loads(idx)['directory']['item'] if i['name'].lower().endswith('.htm') and not re.search(r'fee|ex\d|exhibit', i['name'].lower())]
            if items:
                big = max(items, key=lambda i: int(i.get('size') or 0))
                raw = get(base + big['name'], cache=False)
                if raw: t = clean(raw)
    return t


def main(out):
    C = pd.read_csv(os.path.join(HERE, 'data/companies.csv'))
    rows = []
    for _, r in C.iterrows():
        j = json.loads(get(f'https://data.sec.gov/submissions/CIK{int(r.sec_cik):010d}.json'))
        df = pd.DataFrame(j['filings']['recent'])
        for f in j['filings'].get('files', []):
            t = get('https://data.sec.gov/submissions/' + f['name'])
            if t: df = pd.concat([df, pd.DataFrame(json.loads(t))])
        if r.status == 'established': x = df[df.form.isin(ANN) & (df.filingDate <= CUT)]
        else: x = df[df.form.isin(PRO) & (df.filingDate < str(r.listing_date))]
        best = None
        for _, p in x.sort_values('filingDate', ascending=False).head(8).iterrows():
            base = f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{p.accessionNumber.replace('-', '')}/"
            t = document(base, p.primaryDocument)
            if len(t) < 60000 and best is not None: continue
            ex, ok = extract(t)
            cand = dict(stock_id=r.stock_id, source_form=p.form, source_filing_date=p.filingDate, source_accession=p.accessionNumber,
                        source_url_base=base, text_chars=len(t), text_excerpt=ex)
            if best is None or (len(t) >= 60000 and ok): best = cand
            if len(t) >= 60000 and ok: break
        hdr = get(best['source_url_base'] + best['source_accession'] + '.hdr.sgml') or ''
        m = re.search(r'<ASSIGNED-SIC>(\d+)', hdr)
        best['sic_header'] = m.group(1) if m else None
        rows.append(best); print(r.stock_id, r.ticker, best['source_form'], best['source_filing_date'], best['sic_header'], flush=True)
    ext = pd.DataFrame(rows)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); mod = AutoModel.from_pretrained(MODEL, revision=REV).eval()
    embs = []
    with torch.no_grad():
        for t in ext.text_excerpt:
            w = t.split(); ch = [' '.join(w[i:i + 300]) for i in range(0, min(len(w), 1200), 300)] or ['']
            b = tok(ch, padding=True, truncation=True, max_length=512, return_tensors='pt')
            e = torch.nn.functional.normalize(mod(**b).last_hidden_state[:, 0], dim=-1)   # CLS pooling (bge)
            embs.append(e.mean(0).numpy().astype(np.float64).tolist())
    ext['emb_bge'] = embs
    ext['emb_model'] = f'{MODEL}@{REV}'
    ext.to_parquet(out, index=False)
    print('wrote', out, len(ext))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'external.parquet'))
