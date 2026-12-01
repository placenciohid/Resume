"""Fictional historical receivables positions with scoped credit netting."""
from collections import defaultdict
from datetime import date
from decimal import Decimal
import json


def key(row):
    return tuple(row[k] for k in ('tenant','company','year','document','line'))


def position(rows, cutoff, category='sundry'):
    date.fromisoformat(cutoff)
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError('Duplicate accounting-line identity')
    open_rows, exceptions = [], []
    for row in rows:
        amount = Decimal(row['amount'])
        if not amount.is_finite(): raise ValueError('Amounts must be finite')
        if row['posted'] > cutoff: continue
        if row['cleared'] is not None and row['cleared'] <= cutoff: continue
        if not row['resolved']:
            exceptions.append({'key': list(key(row)), 'reason':'unresolved_source_status'})
        else:
            open_rows.append(row)
    groups = defaultdict(lambda: {'invoices':[], 'on_account':[]})
    for row in open_rows:
        account = tuple(row[k] for k in ('tenant','company','customer','currency'))
        if row['kind'] == 'invoice' and row['category'] == category:
            if Decimal(row['amount']) <= 0: raise ValueError('This example models positive invoice balances only')
            groups[account]['invoices'].append(row)
    for row in open_rows:
        account = tuple(row[k] for k in ('tenant','company','customer','currency'))
        if row['kind'] == 'on_account' and account in groups:
            groups[account]['on_account'].append(row)
    balances=[]
    for account, group in sorted(groups.items()):
        gross = sum((Decimal(r['amount']) for r in group['invoices'] if r['due'] < cutoff), Decimal(0))
        signed_cash = sum((Decimal(r['amount']) for r in group['on_account']), Decimal(0))
        available = max(Decimal(0), -signed_cash)
        deducted = min(gross, available)
        balances.append(dict(zip(('tenant','company','customer','currency'),account),
                             gross_overdue=str(gross), available_credit=str(available),
                             deducted_credit=str(deducted), surplus_credit=str(available-deducted),
                             net_overdue=str(gross-deducted),
                             invoice_keys=[list(key(r)) for r in group['invoices']],
                             credit_keys=[list(key(r)) for r in group['on_account']]))
    totals=[]
    for currency in sorted({r['currency'] for r in balances}):
        selected=[r for r in balances if r['currency']==currency]
        totals.append({'currency':currency, **{field:str(sum((Decimal(r[field]) for r in selected),Decimal(0)))
                       for field in ('gross_overdue','available_credit','deducted_credit','surplus_credit','net_overdue')}})
    return {'as_of':cutoff, 'category':category, 'basis':'Resolved source rows only; unresolved rows remain in review',
            'complete':not exceptions, 'accounts':balances, 'totals_by_currency':totals, 'review_queue':exceptions}


def fixture():
    rows=[]
    def add(document, amount, customer='Red', company='A', currency='USD', line='1',
            due='2026-01-15', posted='2026-01-02', cleared=None, kind='invoice',category='sundry',resolved=True):
        rows.append(dict(tenant='T',company=company,year='2026',document=document,line=line,
                         customer=customer,currency=currency,amount=amount,due=due,
                         posted=posted,cleared=cleared,kind=kind,category=category,resolved=resolved))
    add('D1','1000.00',cleared='2026-02-10')
    add('D1','200.00',line='2',due='2026-02-05')
    add('C1','-400.00',kind='on_account')
    add('C2','50.00',kind='on_account')
    add('D2','600.00',currency='CAD')
    add('C3','-700.00',currency='CAD',kind='on_account')
    add('D3','500.00',customer='Blue')
    add('D1','300.00',company='B')
    add('TR1','900.00',category='trade')
    add('F1','777.00',customer='Green',posted='2026-02-01',due='2026-02-12')
    add('Q1','123.00',customer='Gray',resolved=False)
    add('C4','-50.00',customer='Orange',kind='on_account')
    return rows


def run():
    return {'scope':'Fictional balances, not actual collections or savings',
            'positions':[position(fixture(),d) for d in ('2026-01-31','2026-02-28')]}


if __name__ == '__main__': print(json.dumps(run(),indent=2))
