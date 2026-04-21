"""
Retrieval Pipeline
===================
Orchestrates the full retrieval flow per query type:

1. FACTOID:     Hybrid search (10) -> Rerank to top 3 -> precise chunks
2. ANALYTICAL:  Hybrid search (20) -> Rerank to top 8 -> broad context
3. COMPARATIVE: Decompose -> Retrieve per sub-query -> Merge -> Rerank
4. AMBIGUOUS:   Light retrieval (5) -> Generate clarification suggestions

Each pipeline is optimized for its query type:
- Factoid needs precision (fewer, more relevant chunks)
- Analytical needs breadth (more chunks for synthesis)
- Comparative needs multi-entity coverage (separate retrieval)
- Ambiguous needs just enough context to suggest good follow-ups
"""

from typing import Optional

from loguru import logger

from src.retrieval.query_classifier import QueryType, ClassifiedQuery
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import CrossEncoderReranker


class RetrievalPipeline:
    """
    Query-type-aware retrieval pipeline.
    
    Routes each classified query through the appropriate retrieval
    strategy with different top_k, reranking, and merging behavior.
    """
    
    def __init__(self, vector_store: VectorStore, reranker: CrossEncoderReranker,
                 config: dict):
        self.vector_store = vector_store
        self.reranker = reranker
        self.config = config
        self.strategies = config.get("retrieval", {}).get("strategies", {})
    
    def retrieve(self, classified_query: ClassifiedQuery,
                 filters: Optional[dict] = None) -> list[dict]:
        """
        Route to the appropriate retrieval pipeline based on query type.
        
        Returns list of retrieved chunks with scores.
        """
        query_type = classified_query.query_type
        query = classified_query.original_query
        
        logger.info(f"Retrieving for {query_type.value} query: {query[:80]}...")
        
        if query_type == QueryType.FACTOID:
            return self._retrieve_factoid(query, filters)
        elif query_type == QueryType.ANALYTICAL:
            return self._retrieve_analytical(query, filters)
        elif query_type == QueryType.COMPARATIVE:
            return self._retrieve_comparative(classified_query, filters)
        elif query_type == QueryType.AMBIGUOUS:
            return self._retrieve_ambiguous(query, filters)
        else:
            # Default to factoid
            return self._retrieve_factoid(query, filters)
    
    def _retrieve_factoid(self, query: str,
                          filters: Optional[dict] = None) -> list[dict]:
        """
        Factoid: tight retrieval for specific facts.
        
        Strategy: Hybrid search (10 candidates) -> Rerank to top 3.
        We want high precision — the answer is usually in 1-2 chunks.
        """
        strategy = self.strategies.get("factoid", {})
        initial_k = strategy.get("initial_k", 10)
        rerank_k = strategy.get("rerank_k", 3)
        
        results = self.vector_store.hybrid_search(
            query, top_k=initial_k, filters=filters
        )
        
        reranked = self.reranker.rerank(query, results, top_k=rerank_k)
        
        logger.info(f"  Factoid retrieval: {initial_k} -> {len(reranked)} chunks")
        return reranked
    
    def _retrieve_analytical(self, query: str,
                             filters: Optional[dict] = None) -> list[dict]:
        """
        Analytical: broad retrieval for synthesis.
        
        Strategy: Hybrid search (20 candidates) -> Rerank to top 8.
        Analytical answers need more context — risk factors, strategy details,
        multiple paragraphs contributing to the full picture.
        """
        strategy = self.strategies.get("analytical", {})
        initial_k = strategy.get("initial_k", 20)
        rerank_k = strategy.get("rerank_k", 8)
        
        results = self.vector_store.hybrid_search(
            query, top_k=initial_k, filters=filters
        )
        
        reranked = self.reranker.rerank(query, results, top_k=rerank_k)
        
        logger.info(f"  Analytical retrieval: {initial_k} -> {len(reranked)} chunks")
        return reranked
    
    def _retrieve_comparative(self, classified_query: ClassifiedQuery,
                              filters: Optional[dict] = None) -> list[dict]:
        """
        Comparative: decompose, retrieve separately, merge.
        
        Strategy:
        1. Use the decomposed sub-queries (from classifier)
        2. Retrieve for each sub-query independently
        3. Merge results, ensuring coverage from both entities
        4. Rerank the merged set
        
        This ensures both entities get fair retrieval coverage.
        Without decomposition, one entity often dominates results.
        """
        strategy = self.strategies.get("comparative", {})
        initial_k = strategy.get("initial_k", 15)
        rerank_k = strategy.get("rerank_k", 5)
        
        sub_queries = classified_query.sub_queries
        if not sub_queries or len(sub_queries) < 2:
            # Fallback: treat as analytical
            return self._retrieve_analytical(classified_query.original_query, filters)
        
        # Retrieve for each sub-query
        all_results = []
        seen_ids = set()
        
        for sq in sub_queries:
            results = self.vector_store.hybrid_search(
                sq, top_k=initial_k, filters=filters
            )
            for r in results:
                if r["chunk_id"] not in seen_ids:
                    seen_ids.add(r["chunk_id"])
                    r["sub_query"] = sq
                    all_results.append(r)
        
        # Rerank merged results against the original query
        reranked = self.reranker.rerank(
            classified_query.original_query,
            all_results,
            top_k=rerank_k * 2  # keep more for comparison
        )
        
        logger.info(f"  Comparative retrieval: {len(sub_queries)} sub-queries, "
                    f"{len(all_results)} candidates -> {len(reranked)} chunks")
        return reranked
    
    def _retrieve_ambiguous(self, query: str,
                            filters: Optional[dict] = None) -> list[dict]:
        """
        Ambiguous: light retrieval for generating clarification suggestions.
        
        Strategy: Hybrid search (5 candidates) -> Rerank to top 3.
        We don't need the answer — we need enough context to suggest
        specific, answerable follow-up questions.
        """
        strategy = self.strategies.get("ambiguous", {})
        initial_k = strategy.get("initial_k", 5)
        rerank_k = strategy.get("rerank_k", 3)
        
        results = self.vector_store.hybrid_search(
            query, top_k=initial_k, filters=filters
        )
        
        reranked = self.reranker.rerank(query, results, top_k=rerank_k)
        
        logger.info(f"  Ambiguous retrieval: {initial_k} -> {len(reranked)} chunks")
        return reranked
