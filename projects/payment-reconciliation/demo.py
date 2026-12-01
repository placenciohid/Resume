"""Fictional whole-payment review. Matching never executes cash application."""
from collections import Counter, defaultdict
from decimal import Decimal
import json


def evaluate(payment, tolerance=Decimal('0.01')):
    if tolerance < 0 or not tolerance.is_finite(): raise ValueError('Invalid tolerance')
    if len({r['id'] for r in payment['lines']}) != len(payment['lines']): raise ValueError('Duplicate line IDs')
    values=[payment['amount'],payment['ocr_amount'],payment['bank_amount']]
    values += [r['amount'] for r in payment['lines']]
    values += [s['amount'] for r in payment['lines'] for s in r['source_candidates']]
    if any(not Decimal(v).is_finite() or Decimal(v)!=Decimal(v).quantize(Decimal('.01')) for v in values if v is not None):
        raise ValueError('Amounts must be finite and at cent precision')
    lines=[]
    for line in payment['lines']:
        matches=line['source_candidates']
        reason=None
        if len(matches)!=1: reason='missing_or_ambiguous_source'
        elif matches[0]['source_key'] != line['reference_key']: reason='scoped_identity_mismatch'
        elif matches[0]['currency']!=payment['currency']: reason='currency_mismatch'
        elif matches[0]['cancelled'] is None: reason='cancellation_status_unknown'
        elif matches[0]['cancelled']: reason='cancelled_invoice'
        if reason:
            lines.append({'line':line['id'],'comparison':'difference' if reason in {'cancelled_invoice','currency_mismatch'} else 'unknown',
                          'reason':reason,'source_clearing':'unknown'})
            continue
        source=matches[0]
        difference=Decimal(line['amount'])-Decimal(source['amount'])
        lines.append({'line':line['id'],'source_key':source['source_key'],'comparison':'matched' if abs(difference)<=tolerance else 'difference',
                      'difference':str(difference),'source_clearing':source['clearing'] if source['clearing'] in {'open','cleared'} else 'unknown'})
    line_total=sum((Decimal(r['amount']) for r in payment['lines']),Decimal(0))
    advice_difference=Decimal(payment['amount'])-line_total
    ocr_difference=None if payment['ocr_amount'] is None else Decimal(payment['ocr_amount'])-Decimal(payment['amount'])
    bank_difference=None if payment['bank_amount'] is None else Decimal(payment['bank_amount'])-Decimal(payment['amount'])
    blocked=(any(r['comparison']=='difference' for r in lines) or abs(advice_difference)>tolerance
             or (ocr_difference is not None and abs(ocr_difference)>tolerance)
             or (bank_difference is not None and abs(bank_difference)>tolerance))
    unknown=not lines or any(r['comparison']=='unknown' for r in lines) or ocr_difference is None
    state='blocked' if blocked else 'unknown' if unknown else 'ready_for_review'
    clearing=[r['source_clearing'] for r in lines]
    source_state=('unknown' if not clearing or 'unknown' in clearing else
                  'cleared' if all(v=='cleared' for v in clearing) else 'open_or_mixed')
    return {'payment':payment['id'],'currency':payment['currency'],'amount':payment['amount'],
            'review_state':state,'source_clearing':source_state,'bank_evidence_present':payment['bank_amount'] is not None,
            'advice_difference':str(advice_difference),'ocr_difference':str(ocr_difference) if ocr_difference is not None else None,
            'bank_difference':str(bank_difference) if bank_difference is not None else None,
            'lines':lines,'action':'none — review output only'}


def fixture():
    def line(id, amount, *,source_amount=None,clearing='open',cancelled=False):
        return {'id':id,'amount':amount,'source_candidates':[{'amount':source_amount or amount,'currency':'USD',
                 'clearing':clearing,'cancelled':cancelled}]}
    def payment(id, lines,amount='300.00',ocr='300.00',bank='300.00'):
        for row in lines:
            row['reference_key']=['T','A','2026',id+'-invoice-'+row['id'],'1']
            for source in row['source_candidates']:source['source_key']=list(row['reference_key'])
        return {'id':id,'currency':'USD','amount':amount,'ocr_amount':ocr,'bank_amount':bank,'lines':lines}
    return [payment('P1',[line('1','100.00'),line('2','200.00')]),
            payment('P2',[line('1','100.00'),line('2','200.00',source_amount='203.00')]),
            payment('P3',[line('1','100.00'),{'id':'2','amount':'200.00','source_candidates':[]}]),
            payment('P4',[line('1','100.00'),line('2','200.00')],ocr='330.00'),
            payment('P5',[line('1','100.00',cancelled=None),line('2','200.00')]),
            payment('P6',[line('1','100.00',clearing='cleared'),line('2','200.00',clearing='cleared')],bank=None)]


def run():
    payments=fixture()
    if len({p['id'] for p in payments})!=len(payments): raise ValueError('Duplicate payment IDs')
    rows=[evaluate(p) for p in payments]
    totals=defaultdict(lambda:Decimal(0))
    for r in rows:
        if r['review_state']=='ready_for_review':totals[r['currency']]+=Decimal(r['amount'])
    return {'scope':'Fictional payment evidence; ready for review is not bank settlement or cash recovered',
            'payments':rows,'review_counts':dict(sorted(Counter(r['review_state'] for r in rows).items())),
            'ready_document_values_by_currency':{k:str(v) for k,v in sorted(totals.items())}}


if __name__=='__main__':print(json.dumps(run(),indent=2))
