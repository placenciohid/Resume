"""Cash-forecast cutoff, observation coverage and monetary controls."""
from copy import deepcopy
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'projects/cash-forecasting'
spec = importlib.util.spec_from_file_location('cash_forecasting', FOLDER/'demo.py')
cash = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cash)


class CashForecasting(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((FOLDER/'invoices.json').read_text(encoding='utf-8'))

    def test_future_receipt_changes_cannot_change_the_first_forecast(self):
        original = cash.as_of(self.data['invoices'], '2026-01-04')
        changed = deepcopy(self.data['invoices'])
        for row in changed:
            if row['receipt_known_on'] and row['receipt_known_on'] > '2026-01-04':
                row['received_on'] = '2026-02-20'
                row['receipt_known_on'] = '2026-02-21'
        self.assertEqual(cash.predict(original), cash.predict(cash.as_of(changed, '2026-01-04')))
        self.assertTrue(all('received_on' not in r and 'receipt_known_on' not in r for r in original['open_invoices']))

    def test_late_posted_receipt_is_not_training_history_until_known(self):
        first = cash.as_of(self.data['invoices'], '2026-01-04')
        second = cash.as_of(self.data['invoices'], '2026-01-11')
        self.assertNotIn('late-posting', [r['id'] for r in first['history']])
        self.assertIn('late-posting', [r['id'] for r in second['history']])

    def test_future_invoice_is_excluded_and_new_customer_uses_portfolio_history(self):
        first = cash.as_of(self.data['invoices'], '2026-01-04')
        self.assertNotIn('future-billing', [r['id'] for r in first['open_invoices']])
        new = next(r for r in cash.predict(first) if r['id'] == 'new-customer')
        self.assertEqual(new['history_scope'], 'portfolio')

    def test_window_boundary_and_actual_receipts_reconcile(self):
        output = cash.run(self.data)
        lookup = {r['id']: r for r in self.data['invoices']}
        for window in output['windows']:
            total = sum((Decimal(lookup[i]['amount']) for i in window['actual_receipt_invoice_ids']), Decimal(0))
            self.assertEqual(total, Decimal(window['actual_known_invoice_receipts_usd']))
            for invoice_id in window['actual_receipt_invoice_ids']:
                received = lookup[invoice_id]['received_on']
                self.assertTrue(window['issue_on'] < received <= window['window_end'])
        self.assertEqual(len(output['windows']), 6)

    def test_only_known_open_invoices_received_inside_the_next_seven_days_are_scored(self):
        data = {'description':'Hand-calculated boundary fixture', 'issue_dates':['2026-01-04'],
                'observed_through':'2026-01-30', 'invoices':[]}
        for id, received, amount, issued in [('already-paid','2026-01-04','1000.00','2025-12-01'),
                                            ('first-day','2026-01-05','100.00','2025-12-01'),
                                            ('last-day','2026-01-11','200.00','2025-12-01'),
                                            ('outside','2026-01-12','300.00','2025-12-01'),
                                            ('not-yet-issued','2026-01-07','500.00','2026-01-05')]:
            data['invoices'].append({'id':id, 'customer':'A', 'currency':'USD', 'amount':amount,
                                     'issued_on':issued, 'due_on':'2026-01-05',
                                     'received_on':received, 'receipt_known_on':received})
        window = cash.run(data)['windows'][0]
        self.assertEqual(set(window['actual_receipt_invoice_ids']), {'first-day','last-day'})
        self.assertEqual(window['actual_known_invoice_receipts_usd'], '300.00')

    def test_error_metric_handles_zero_receipt_week_and_sign(self):
        rows = [{'actual_known_invoice_receipts_usd': '0.00', 'forecast': '100.00'},
                {'actual_known_invoice_receipts_usd': '200.00', 'forecast': '150.00'}]
        result = cash.score(rows, 'forecast')
        self.assertEqual(result['weekly_mae_usd'], '75.00')
        self.assertEqual(result['mean_bias_usd'], '25.00')

    def test_incomplete_horizons_duplicates_and_mixed_currencies_are_rejected(self):
        bad = deepcopy(self.data)
        bad['observed_through'] = '2026-01-06'
        with self.assertRaises(ValueError): cash.run(bad)
        bad = deepcopy(self.data)
        bad['invoices'].append(bad['invoices'][0])
        with self.assertRaises(ValueError): cash.run(bad)
        bad = deepcopy(self.data)
        bad['invoices'][0]['currency'] = 'CAD'
        with self.assertRaises(ValueError): cash.run(bad)


if __name__ == '__main__':
    unittest.main()
