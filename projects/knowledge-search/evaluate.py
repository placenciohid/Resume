"""Fixed lexical retrieval baselines on the published BEIR SciFact test split.

No query labels are used to fit the indexes. Parameters are fixed before scoring;
train labels supply the separate, explicitly curated browser demonstration only.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/'data/public/scifact'

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]

def read_qrels(path):
    result = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream, delimiter='\t'):
            if int(r['score']) > 0:
                result.setdefault(r['query-id'], {})[r['corpus-id']] = int(r['score'])
    return result

def scores_at_k(ranking, relevant, k=10):
    retrieved = ranking[:k]
    gains = [relevant.get(doc,0) for doc in retrieved]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    dcg = sum((2**g-1)/math.log2(i+2) for i,g in enumerate(gains))
    idcg = sum((2**g-1)/math.log2(i+2) for i,g in enumerate(ideal))
    return {'recall_at_10':sum(doc in relevant for doc in retrieved)/len(relevant),
            'mrr_at_10':next((1/(i+1) for i,doc in enumerate(retrieved) if doc in relevant),0),
            'ndcg_at_10':dcg/idcg if idcg else 0}

def top_indices(scores, ids, k=100):
    # Explicit ID tie-breaker makes equal and zero scores reproducible.
    return sorted(range(len(ids)), key=lambda i:(-float(scores[i]),ids[i]))[:k]

class RetrievalIndex:
    def __init__(self, documents):
        self.documents = sorted(documents,key=lambda d:d['_id'])
        self.ids = [d['_id'] for d in self.documents]
        texts = [d['title']+' '+d['text'] for d in self.documents]
        self.counts = CountVectorizer(lowercase=True, stop_words='english')
        count = self.counts.fit_transform(texts).astype(float).tocsr()
        lengths = np.asarray(count.sum(axis=1)).ravel()
        avg = lengths.mean()
        frequency = np.bincount(count.indices, minlength=count.shape[1])
        idf = np.log(1+(len(texts)-frequency+.5)/(frequency+.5))
        row = np.repeat(np.arange(count.shape[0]), np.diff(count.indptr))
        count.data = idf[count.indices] * count.data*2.5/(count.data+1.5*(.25+.75*lengths[row]/avg))
        self.bm = count
        self.tfidf = TfidfVectorizer(lowercase=True, stop_words='english',ngram_range=(1,2),min_df=2,sublinear_tf=True)
        self.tf = self.tfidf.fit_transform(texts)

    def retrieve(self, query):
        q = self.counts.transform([query]).astype(float)
        q.data[:] = 1 # one contribution per unique query term
        bm = (self.bm@q.T).toarray().ravel()
        tf = (self.tf@self.tfidf.transform([query]).T).toarray().ravel()
        br, tr = top_indices(bm,self.ids), top_indices(tf,self.ids)
        fusion = np.zeros(len(self.ids))
        for ranking, values in [(br,bm),(tr,tf)]:
            for rank,i in enumerate(ranking,1):
                if values[i]>0: fusion[i] += 1/(60+rank)
        rankings = {'bm25':br,'tfidf':tr,'rrf':top_indices(fusion,self.ids)}
        return {name:[self.ids[i] for i in ranking[:10]] for name,ranking in rankings.items()}

def run():
    docs = read_jsonl(DATA/'corpus.jsonl')
    queries = {q['_id']:q['text'] for q in read_jsonl(DATA/'queries.jsonl')}
    labels = read_qrels(DATA/'qrels/test.tsv')
    train = read_qrels(DATA/'qrels/train.tsv')
    assert not(set(labels)&set(train)), 'Train/test query IDs overlap'
    index = RetrievalIndex(docs)
    known = set(index.ids)
    assert all(set(rel)<=known for rel in labels.values())
    details = []
    for qid in sorted(labels):
        ranking = index.retrieve(queries[qid])
        details.append({'query_id':qid,'query':queries[qid],'relevant_documents':labels[qid],
                        'rankings':ranking,'metrics':{m:scores_at_k(r,labels[qid]) for m,r in ranking.items()}})
    metrics = {m:{k:round(sum(r['metrics'][m][k] for r in details)/len(details),6)
                 for k in ['recall_at_10','mrr_at_10','ndcg_at_10']} for m in ['bm25','tfidf','rrf']}
    result = {'dataset':'BEIR SciFact','corpus_documents':len(docs),'test_queries':len(details),
              'train_queries':len(train),'parameters':{'bm25_k1':1.5,'bm25_b':.75,'rrf_constant':60,'fusion_depth':100},
              'protocol':'Published test qrels; fixed parameters; no test-label tuning. Document-level lexical retrieval, not semantic embeddings or claim verification.',
              'source_sha256':{str(p.relative_to(DATA)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.rglob('*')) if p.suffix in ['.jsonl','.tsv']},
              'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__},
              'metrics':metrics,'queries':details}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--write',action='store_true'); args=parser.parse_args()
    result=run(); print(json.dumps({k:v for k,v in result.items() if k!='queries'},indent=2))
    if args.write: (HERE/'benchmark-results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    elif (HERE/'benchmark-results.json').exists():
        recorded=json.loads((HERE/'benchmark-results.json').read_text(encoding='utf-8'))
        assert recorded['metrics']==result['metrics'], 'Metric snapshot differs; inspect before using --write'
        assert recorded['source_sha256']==result['source_sha256'], 'Source data changed'
        assert recorded['queries']==result['queries'], 'Per-query rankings or metrics changed'
