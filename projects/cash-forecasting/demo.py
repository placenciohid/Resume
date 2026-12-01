"""Fictional seven-day cash forecast with explicit information cutoffs.

Python 3.10+, standard library only. Outcomes are removed from each open-invoice
snapshot before prediction. The original professional forecasting trial is not
reconstructed here.
"""
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import json
import math

HERE = Path(__file__).resolve().parent
CENT = Decimal('0.01')


def money(value):
    return str(Decimal(value).quantize(CENT))


def validate(data):
    seen = set()
    for row in data['invoices']:
        if row['id'] in seen:
            raise ValueError('Invoice IDs must be unique')
        seen.add(row['id'])
        amount = Decimal(row['amount'])
        if not amount.is_finite() or amount <= 0 or amount != amount.quantize(CENT):
            raise ValueError('Use positive monetary amounts with at most two decimals')
        if row['currency'] != 'USD':
            raise ValueError('This fixture is USD-only; currencies must not be combined')
        issued, due = date.fromisoformat(row['issued_on']), date.fromisoformat(row['due_on'])
        if issued > due:
            raise ValueError('Issue date must not follow the due date')
        paid, known = row['received_on'], row['receipt_known_on']
        if (paid is None) != (known is None):
            raise ValueError('Receipt and availability dates must be supplied together')
        if paid and not (issued <= date.fromisoformat(paid) <= date.fromisoformat(known)
                         <= date.fromisoformat(data['observed_through'])):
            raise ValueError('Receipt dates must be ordered and within observation coverage')
    origins = [date.fromisoformat(d) for d in data['issue_dates']]
    if origins != sorted(set(origins)) or not origins:
        raise ValueError('Supply distinct chronological issue dates')
    if any((b-a).days < 7 for a, b in zip(origins, origins[1:])):
        raise ValueError('The seven-day scoring windows must not overlap')
    if origins[-1]+timedelta(days=7) > date.fromisoformat(data['observed_through']):
        raise ValueError('Each forecast needs a complete seven-day observation window')


def as_of(invoices, issue_on):
    """Return only fields observable at the end of the issue date."""
    cutoff = date.fromisoformat(issue_on)
    open_items, history = [], []
    for row in invoices:
        if date.fromisoformat(row['issued_on']) > cutoff:
            continue
        if row['receipt_known_on'] and date.fromisoformat(row['receipt_known_on']) <= cutoff:
            history.append({'id': row['id'], 'customer': row['customer'],
                            'delay_days': (date.fromisoformat(row['received_on'])-date.fromisoformat(row['due_on'])).days})
        else:
            open_items.append({k: row[k] for k in ('id', 'customer', 'amount', 'currency', 'due_on')})
    return {'issue_on': issue_on, 'open_invoices': sorted(open_items, key=lambda r: r['id']),
            'history': sorted(history, key=lambda r: r['id'])}


def predict(snapshot):
    """Predict from the sanitized snapshot, without access to future receipts."""
    issue = date.fromisoformat(snapshot['issue_on'])
    horizon_end = issue+timedelta(days=7)
    history = snapshot['history']
    predictions = []
    for item in snapshot['open_invoices']:
        customer_history = [r for r in history if r['customer'] == item['customer']]
        used = customer_history or history
        delay = math.ceil(median(r['delay_days'] for r in used)) if used else 0
        due = date.fromisoformat(item['due_on'])
        baseline_date = max(due, issue+timedelta(days=1))
        adjusted_date = max(due+timedelta(days=delay), issue+timedelta(days=1))
        predictions.append({**item, 'delay_days': delay,
                            'history_scope': 'customer' if customer_history else ('portfolio' if history else 'none'),
                            'history_ids': [r['id'] for r in used],
                            'due_date_baseline_on': baseline_date.isoformat(),
                            'delay_adjusted_on': adjusted_date.isoformat(),
                            'due_date_in_window': baseline_date <= horizon_end,
                            'delay_adjusted_in_window': adjusted_date <= horizon_end})
    return predictions


def score(rows, prediction_key):
    errors = [Decimal(r[prediction_key])-Decimal(r['actual_known_invoice_receipts_usd']) for r in rows]
    if not errors:
        raise ValueError('At least one evaluation window is required')
    return {'weekly_mae_usd': money(sum(map(abs, errors))/len(errors)),
            'mean_bias_usd': money(sum(errors)/len(errors)),
            'bias_definition': 'forecast minus actual; positive means over-forecast'}


def run(data):
    validate(data)
    lookup = {r['id']: r for r in data['invoices']}
    windows = []
    for issue_on in data['issue_dates']:
        issue, end = date.fromisoformat(issue_on), date.fromisoformat(issue_on)+timedelta(days=7)
        snapshot = as_of(data['invoices'], issue_on)
        predictions = predict(snapshot)
        actual = []
        for prediction in predictions:
            original = lookup[prediction['id']]
            if original['received_on'] and issue < date.fromisoformat(original['received_on']) <= end:
                actual.append(original)
        windows.append({'issue_on': issue_on, 'window_start': (issue+timedelta(days=1)).isoformat(),
                        'window_end': end.isoformat(), 'observed_receipt_history_count': len(snapshot['history']),
                        'open_invoice_count': len(predictions),
                        'actual_known_invoice_receipts_usd': money(sum((Decimal(r['amount']) for r in actual), Decimal(0))),
                        'actual_receipt_invoice_ids': [r['id'] for r in actual],
                        'due_date_baseline_usd': money(sum((Decimal(r['amount']) for r in predictions if r['due_date_in_window']), Decimal(0))),
                        'delay_adjusted_usd': money(sum((Decimal(r['amount']) for r in predictions if r['delay_adjusted_in_window']), Decimal(0))),
                        'invoice_predictions': predictions})
    return {'scope': data['description'], 'currency': 'USD', 'ledger_records': len(lookup),
            'windows': windows, 'metrics': {'due_date_baseline': score(windows, 'due_date_baseline_usd'),
                                           'delay_adjusted': score(windows, 'delay_adjusted_usd')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Explicitly refresh the result snapshot')
    args = parser.parse_args()
    raw = (HERE/'invoices.json').read_text(encoding='utf-8').replace('\r\n', '\n')
    report = {'input_sha256': sha256(raw.encode()).hexdigest(), 'results': run(json.loads(raw))}
    target = HERE/'results.json'
    if args.write:
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
    elif report != json.loads(target.read_text(encoding='utf-8')):
        raise AssertionError('Inputs or results changed; investigate before using --write')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
