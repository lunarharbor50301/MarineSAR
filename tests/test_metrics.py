import unittest
from retrieval.rerank_hq import rank_pairs, retrieval_metrics


class RetrievalTest(unittest.TestCase):
    def test_missing_and_multiple_matches(self):
        def group(labels):
            return [dict(supplied_score_label=x,predicted_label=0) for x in labels]
        m = retrieval_metrics([group([None,0,1,1]),group([1]),group([0]),group([None])])
        self.assertEqual(m['queries_with_reference_positive'],2)
        self.assertEqual(m['mrr'],.75)
        self.assertEqual(m['hit_at_1'],.5)
        self.assertEqual(m['hit_at_5'],1)
        self.assertEqual(m['recall_at_5'],1)

    def test_ties(self):
        rows = [dict(pair_id=i,query_id='x',video_id=v,start_seconds=0,end_seconds=2)
                for i,v in enumerate(['b','a'])]
        result = rank_pairs(rows,{0:.3,1:.3})['x']
        self.assertEqual([x['video_id'] for x in result],['a','b'])
