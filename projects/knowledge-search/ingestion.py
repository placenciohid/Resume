"""Validate already-extracted fictional pages before indexing; does not run OCR."""
from collections import Counter
from hashlib import sha256
import json
import math


def ingest(records, dimensions=3):
    accepted, quarantine, seen = [], [], set()
    for index, row in enumerate(records):
        identity=(row.get('document'),row.get('revision'),row.get('page'))
        reason=None
        if (not all(isinstance(v,str) and v.strip() for v in identity[:2])
                or not isinstance(identity[2],int) or isinstance(identity[2],bool) or identity[2] < 1
                or not isinstance(row.get('source'),str) or not row['source'].strip()):
            reason='missing_provenance'
        elif row.get('active') is not True: reason='superseded_revision'
        elif row.get('status') != 'success': reason='extraction_failed'
        elif not row.get('text','').strip(): reason='empty_text'
        else:
            vector=row.get('embedding',[])
            if (not isinstance(vector,(list,tuple)) or len(vector)!=dimensions or not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in vector)
                    or not any(v != 0 for v in vector)):
                reason='invalid_embedding'
            elif identity in seen: reason='duplicate_page'
        if reason:
            quarantine.append({'input_row':index,'document':row.get('document'),'page':row.get('page'),'reason':reason})
            continue
        seen.add(identity)
        page_id=sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest()[:24]
        accepted.append({'page_id':page_id,'document':row['document'],'revision':row['revision'],
                         'page':row['page'],'source':row['source'],'text':row['text']})
    return {'input_pages':len(records),'index_ready_pages':accepted,'quarantine':quarantine,
            'reason_counts':dict(sorted(Counter(r['reason'] for r in quarantine).items()))}


def fixture():
    good={'document':'manual-a','revision':'1','page':1,'source':'fictional/manual-a.pdf',
          'active':True,'status':'success','text':'Inspect the pump before restarting.', 'embedding':[.1,.2,.3]}
    return [good, {**good,'page':2,'embedding':[]},
            {**good,'page':3,'status':'failed','text':''},
            {**good,'document':'manual-b','text':'  '},
            {**good,'document':None},dict(good),
            {**good,'document':'manual-d','revision':'2','active':False},
            {**good,'document':'manual-d','revision':'3','source':'fictional/manual-d.pdf'}]


def run():
    return {'scope':'Fictional ingestion contract; no OCR, embeddings service or employer data',
            'manifest':ingest(fixture())}


if __name__ == '__main__': print(json.dumps(run(),indent=2))
