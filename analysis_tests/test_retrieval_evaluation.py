"""Hand-checked ranking metrics and independent query-split boundaries."""
import importlib.util
from pathlib import Path
import math
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('retrieval',ROOT/'projects/knowledge-search/evaluate.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class RetrievalEvaluation(unittest.TestCase):
    def test_multiple_relevant_documents_and_rank_discount(self):
        score=module.scores_at_k(['wrong','a','b'],{'a':1,'b':1})
        self.assertEqual(score['recall_at_10'],1)
        self.assertEqual(score['mrr_at_10'],.5)
        self.assertAlmostEqual(score['ndcg_at_10'],(1/math.log2(3)+.5)/(1+1/math.log2(3)))

    def test_relevant_result_outside_top_ten_is_not_counted(self):
        self.assertEqual(module.scores_at_k([str(i) for i in range(11)],{'10':1}),
                         {'recall_at_10':0,'mrr_at_10':0,'ndcg_at_10':0})

    def test_public_train_and_test_query_ids_do_not_overlap(self):
        train=module.read_qrels(module.DATA/'qrels/train.tsv')
        test=module.read_qrels(module.DATA/'qrels/test.tsv')
        self.assertEqual(len(test),300)
        self.assertFalse(set(train)&set(test))

if __name__=='__main__':unittest.main()
