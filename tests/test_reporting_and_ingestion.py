"""Financial scope, whole-payment gates and page-provenance controls."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
reporting=load('reporting_controls','projects/commercial-reporting/reporting_controls.py')
pages=load('ingestion_controls','projects/knowledge-search/ingestion.py')
payments=load('payment_workflow','projects/payment-reconciliation/demo.py')


class ReportingControls(unittest.TestCase):
    def test_historical_open_status_does_not_use_todays_closed_state(self):
        rows=reporting.fixture()
        before=reporting.position(rows,'2026-01-31')
        after=reporting.position(rows,'2026-02-28')
        a=lambda r:next(x for x in r['accounts'] if x['company']=='A' and x['customer']=='Red' and x['currency']=='USD')
        self.assertEqual(a(before)['gross_overdue'],'1000.00')
        self.assertEqual(a(after)['gross_overdue'],'200.00')

    def test_credits_cannot_cross_accounts_companies_or_currencies(self):
        r=reporting.position(reporting.fixture(),'2026-01-31')
        find=lambda company,customer,currency:next(x for x in r['accounts'] if (x['company'],x['customer'],x['currency'])==(company,customer,currency))
        self.assertEqual(find('A','Red','USD')['net_overdue'],'650.00')
        self.assertEqual(find('A','Blue','USD')['net_overdue'],'500.00')
        self.assertEqual(find('B','Red','USD')['net_overdue'],'300.00')
        self.assertEqual(find('A','Red','CAD')['net_overdue'],'0.00')
        self.assertEqual(find('A','Red','CAD')['surplus_credit'],'100.00')

    def test_unresolved_is_visible_and_future_posting_is_excluded(self):
        result=reporting.position(reporting.fixture(),'2026-01-31')
        self.assertFalse(result['complete']);self.assertEqual(len(result['review_queue']),1)
        self.assertNotIn('Green',[r['customer'] for r in result['accounts']])

    def test_full_accounting_key_allows_reused_document_but_rejects_duplicate_line(self):
        rows=reporting.fixture();reporting.position(rows,'2026-01-31')
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):reporting.position(rows,'2026-01-31')


class PageIngestion(unittest.TestCase):
    def test_every_input_is_indexed_or_visible_in_quarantine(self):
        result=pages.ingest(pages.fixture())
        self.assertEqual(len(result['index_ready_pages']),2)
        self.assertEqual(len(result['quarantine']),6)
        self.assertEqual(result['input_pages'],len(result['index_ready_pages'])+len(result['quarantine']))

    def test_reprocessing_keeps_identity_but_revision_change_changes_it(self):
        row=pages.fixture()[0]
        first=pages.ingest([row])['index_ready_pages'][0]
        self.assertEqual(first,pages.ingest([dict(row)])['index_ready_pages'][0])
        revised=pages.ingest([{**row,'revision':'2'}])['index_ready_pages'][0]
        self.assertNotEqual(first['page_id'],revised['page_id'])
        self.assertEqual(first['source'],row['source']);self.assertEqual(first['page'],1)

    def test_empty_failed_superseded_and_missing_evidence_never_enter_the_index(self):
        reasons=pages.ingest(pages.fixture())['reason_counts']
        self.assertEqual(set(reasons),{'invalid_embedding','extraction_failed','empty_text','missing_provenance','duplicate_page','superseded_revision'})

    def test_nonfinite_embedding_and_boolean_page_are_not_valid_evidence(self):
        row=pages.fixture()[0]
        result=pages.ingest([{**row,'embedding':[float('nan'),0,1]},{**row,'page':True}])
        self.assertFalse(result['index_ready_pages'])


class WholePaymentReview(unittest.TestCase):
    def test_one_good_line_does_not_release_the_rest_of_a_payment(self):
        result=payments.evaluate(payments.fixture()[1])
        self.assertEqual(result['lines'][0]['comparison'],'matched')
        self.assertEqual(result['review_state'],'blocked')

    def test_missing_ambiguous_and_missing_cancellation_status_remain_unknown(self):
        self.assertEqual(payments.evaluate(payments.fixture()[2])['review_state'],'unknown')
        self.assertEqual(payments.evaluate(payments.fixture()[4])['review_state'],'unknown')
        row=deepcopy(payments.fixture()[0]);row['lines'][0]['source_candidates']*=2
        self.assertEqual(payments.evaluate(row)['review_state'],'unknown')

    def test_ocr_or_bank_amount_difference_blocks_the_whole_payment(self):
        self.assertEqual(payments.evaluate(payments.fixture()[3])['review_state'],'blocked')
        row=deepcopy(payments.fixture()[0]);row['bank_amount']='310.00'
        self.assertEqual(payments.evaluate(row)['review_state'],'blocked')

    def test_source_clearing_is_not_bank_confirmation_and_document_is_counted_once(self):
        result=payments.evaluate(payments.fixture()[5])
        self.assertEqual(result['source_clearing'],'cleared')
        self.assertFalse(result['bank_evidence_present'])
        self.assertEqual(payments.run()['ready_document_values_by_currency'],{'USD':'600.00'})
        self.assertEqual(result['action'],'none — review output only')

    def test_duplicate_line_ids_and_nonfinite_amounts_are_rejected(self):
        row=deepcopy(payments.fixture()[0]);row['lines'].append(row['lines'][0])
        with self.assertRaises(ValueError):payments.evaluate(row)
        row=deepcopy(payments.fixture()[0]);row['amount']='NaN'
        with self.assertRaises(ValueError):payments.evaluate(row)

    def test_known_currency_conflict_is_blocked_not_merely_missing(self):
        row=deepcopy(payments.fixture()[0]);row['lines'][0]['source_candidates'][0]['currency']='CAD'
        self.assertEqual(payments.evaluate(row)['review_state'],'blocked')

    def test_same_reference_number_in_another_company_is_not_a_match(self):
        row=deepcopy(payments.fixture()[0]);row['lines'][0]['source_candidates'][0]['source_key'][1]='B'
        self.assertEqual(payments.evaluate(row)['review_state'],'unknown')


if __name__=='__main__':unittest.main()
