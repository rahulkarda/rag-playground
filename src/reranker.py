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

class BM25Reranker:
    """
    Prototype BM25 reranker: takes a query and a list of candidate documents,
    scores each candidate using BM25, and returns top-k reranked candidates.
    This is useful as a reranking stage after initial retrieval (dense, hybrid, etc).
    """
    def __init__(
        self, 
        k: Optional[int] = None, 
        k1: float = 1.5, 
        b: float = 0.75,
        tokenizer: Optional[Callable[[str], List[str]]] = None
    ):
        self.k = k
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer

    def _tokenize(self, text: str) -> List[str]:
        if self.tokenizer is not None:
            return self.tokenizer(text)
        # Simple whitespace tokenizer
        return text.lower().split()

    def rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank candidates using BM25 keyword matching.
        Args:
            query (str): input query
            candidates (List[Dict]): list of dicts with 'text' field
        Returns:
            List[Dict]: reranked candidates (up to k if specified), each with added 'bm25_score'
        """
        if not candidates:
            return []

        from rank_bm25 import BM25Okapi
        docs = [cand['text'] for cand in candidates]
        tokenized_docs = [self._tokenize(doc) for doc in docs]
        bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b)
        query_tokens = self._tokenize(query)
        scores = bm25.get_scores(query_tokens)
        limit = self.k if self.k is not None else len(candidates)
        top_idx = np.argsort(scores)[::-1][:limit]

        return [
            {**candidates[idx], 'bm25_score': float(scores[idx])}
            for idx in top_idx
        ]

    def rerank_batch(
        self,
        queries: List[str],
        candidates_list: List[List[Dict[str, Any]]]
    ) -> List[List[Dict[str, Any]]]:
        """
        Rerank candidate documents for a batch of queries.
        Args:
            queries (List[str]): list of input queries
            candidates_list (List[List[Dict]]): list of candidate lists corresponding to queries
        Returns:
            List[List[Dict]]: reranked candidates for each query
        """
        return [
            self.rerank(query, cands)
            for query, cands in zip(queries, candidates_list)
        ]
