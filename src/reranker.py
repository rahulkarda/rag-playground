"""
BM25 reranking utility for retrieval-augmented generation (RAG).

This module provides:
- BM25Reranker: reranks a list of candidate documents given a query
- Useful as a reranking stage after initial retrieval (dense, hybrid, etc)

Usage:
    from src.reranker import BM25Reranker
    reranker = BM25Reranker(k=5, k1=1.5, b=0.75)
    reranked = reranker.rerank(query, candidates)
    # candidates: list of dicts with 'text' field
    # reranked: top-k candidates with added 'bm25_score'

Relies on rank_bm25 for sparse keyword matching. Designed for quick experimentation with reranking strategies.
"""
from typing import List, Dict, Any, Optional, Callable
import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None


class BM25Reranker:
    """
    BM25 reranker: scores candidate documents against a query using BM25
    keyword matching and returns top-k reranked results.
    """
    def __init__( 
        self, 
        k: Optional[int] = None, 
        k1: float = 1.5, 
        b: float = 0.75,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        score_threshold: Optional[float] = None
    ):
        """
        Initialize the BM25 reranker.

        Args:
            k (int, optional): Maximum number of candidates to return. Returns all if None.
            k1 (float): BM25 term frequency saturation parameter (default 1.5).
            b (float): BM25 document length normalization parameter (default 0.75).
            tokenizer (callable, optional): Custom tokenizer function taking str and returning list of tokens.
            score_threshold (float, optional): Default minimum BM25 score filter threshold.
        """
        if k is not None and k <= 0:
            raise ValueError("k must be a positive integer if specified")
        self.k = k
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self.score_threshold = score_threshold

    def _tokenize(self, text: str) -> List[str]:
        if self.tokenizer is not None:
            return self.tokenizer(text)
        return text.lower().split()

    def _compute_scores(self, query: str, docs: List[str]) -> np.ndarray:
        """
        Compute BM25 scores for a list of document strings against a query.
        """
        if BM25Okapi is None:
            raise ImportError("rank_bm25 is required for BM25Reranker. Install via `pip install rank-bm25`.")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return np.zeros(len(docs), dtype=float)

        tokenized_docs = [self._tokenize(doc) for doc in docs]
        bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b)
        return np.asarray(bm25.get_scores(query_tokens), dtype=float)

    def rerank(
        self, 
        query: str,
        candidates: List[Dict[str, Any]],
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidates using BM25 keyword matching.
        Args:
            query (str): input query
            candidates (List[Dict]): list of dicts with 'text' field
            score_threshold (float, optional): minimum BM25 score to include candidate
        Returns:
            List[Dict]: reranked candidates (up to k if specified), each with added 'bm25_score'
        """
        if not candidates:
            return []

        docs = [cand.get('text', '') for cand in candidates]
        scores = self._compute_scores(query, docs)

        limit = self.k if self.k is not None else len(candidates)
        top_indices = np.argsort(-scores, kind='stable')

        threshold = score_threshold if score_threshold is not None else self.score_threshold

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if threshold is not None and score < threshold:
                continue
            results.append({**candidates[idx], 'bm25_score': score})
            if len(results) == limit:
                break

        return results

    def rerank_batch(
        self, 
        queries: List[str],
        candidates_list: List[List[Dict[str, Any]]],
        score_threshold: Optional[float] = None
    ) -> List[List[Dict[str, Any]]]:
        """
        Rerank candidate documents for a batch of queries.
        Args:
            queries (List[str]): list of input queries
            candidates_list (List[List[Dict]]): list of candidate lists corresponding to queries
            score_threshold (float, optional): minimum BM25 score to include candidate
        Returns:
            List[List[Dict]]: reranked candidates for each query
        """
        if len(queries) != len(candidates_list):
            raise ValueError(
                f"Number of queries ({len(queries)}) does not match candidates_list ({len(candidates_list)})"
            )

        return [
            self.rerank(query, cands, score_threshold=score_threshold)
            for query, cands in zip(queries, candidates_list)
        ]
