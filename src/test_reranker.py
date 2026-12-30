import unittest
from src.reranker import BM25Reranker, BM25Okapi


class TestBM25Reranker(unittest.TestCase):
    def test_init_invalid_k(self):
        with self.assertRaises(ValueError):
            BM25Reranker(k=0)
        with self.assertRaises(ValueError):
            BM25Reranker(k=-1)

    def test_empty_candidates(self):
        reranker = BM25Reranker(k=3)
        self.assertEqual(reranker.rerank("query", []), [])

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_basic(self):
        reranker = BM25Reranker()
        candidates = [
            {"id": 1, "text": "apples and oranges"},
            {"id": 2, "text": "python programming and machine learning"},
            {"id": 3, "text": "deep learning with python"},
        ]
        results = reranker.rerank("python learning", candidates)
        self.assertEqual(len(results), 3)
        self.assertIn("bm25_score", results[0])
        self.assertIn(results[0]["id"], [2, 3])
        self.assertEqual(results[-1]["id"], 1)

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_top_k(self):
        reranker = BM25Reranker(k=2)
        candidates = [
            {"id": 1, "text": "apple banana"},
            {"id": 2, "text": "banana cherry"},
            {"id": 3, "text": "banana date"},
        ]
        results = reranker.rerank("banana", candidates)
        self.assertEqual(len(results), 2)

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_score_threshold(self):
        reranker = BM25Reranker(score_threshold=0.01)
        candidates = [
            {"id": 1, "text": "machine learning in python"},
            {"id": 2, "text": "completely unrelated text about cooking"},
        ]
        results = reranker.rerank("machine learning", candidates)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], 1)

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_empty_query(self):
        reranker = BM25Reranker()
        candidates = [{"id": 1, "text": "some text"}]
        results = reranker.rerank("", candidates)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["bm25_score"], 0.0)

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_custom_tokenizer(self):
        reranker = BM25Reranker(tokenizer=lambda s: s.strip().split())
        candidates = [
            {"id": 1, "text": "fast quick brown fox"},
            {"id": 2, "text": "lazy dog"},
        ]
        results = reranker.rerank("quick fox", candidates)
        self.assertEqual(results[0]["id"], 1)

    @unittest.skipIf(BM25Okapi is None, "rank_bm25 not installed")
    def test_rerank_batch(self):
        reranker = BM25Reranker(k=1)
        queries = ["apples", "dogs"]
        candidates = [
            [{"id": 1, "text": "fresh apples"}, {"id": 2, "text": "sleeping dogs"}],
            [{"id": 1, "text": "fresh apples"}, {"id": 2, "text": "sleeping dogs"}],
        ]
        batch_results = reranker.rerank_batch(queries, candidates)
        self.assertEqual(len(batch_results), 2)
        self.assertEqual(batch_results[0][0]["id"], 1)
        self.assertEqual(batch_results[1][0]["id"], 2)

    def test_rerank_batch_mismatched_length(self):
        reranker = BM25Reranker()
        with self.assertRaises(ValueError):
            reranker.rerank_batch(["q1"], [[], []])


if __name__ == "__main__":
    unittest.main()
