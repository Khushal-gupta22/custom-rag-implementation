"""
Cross-Encoder Reranker
=======================
After initial bi-encoder retrieval (fast, approximate), reranks the
top candidates using a cross-encoder that jointly attends to query
and document together.

Why reranking matters:
- Bi-encoders encode query and document separately, then compute
  cosine similarity. This is fast (100ms for 10K docs) but approximate.
- Cross-encoders process [query, document] pairs together through
  the full transformer attention mechanism. This is slow (100ms per pair)
  but gives 15-20% better ranking quality.
- Production search engines (Google, Bing) use exactly this two-stage
  approach: fast retrieval → precise reranking.

Model: ms-marco-MiniLM-L-12-v2 (trained on MS MARCO passage ranking)
"""

from loguru import logger


class CrossEncoderReranker:
    """Reranks retrieval results using a cross-encoder model."""
    
    def __init__(self, config: dict):
        self.config = config
        reranker_config = config.get("reranker", {})
        self.model_name = reranker_config.get(
            "model_name", "cross-encoder/ms-marco-MiniLM-L-12-v2"
        )
        self.batch_size = reranker_config.get("batch_size", 32)
        self._model = None
    
    @property
    def model(self):
        """Lazy-load cross-encoder model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading cross-encoder: {self.model_name}")
            self._model = CrossEncoder(self.model_name, max_length=512)
            logger.info("Cross-encoder loaded")
        return self._model
    
    def rerank(self, query: str, results: list[dict], top_k: int = 5) -> list[dict]:
        """
        Rerank retrieval results using cross-encoder.
        
        Args:
            query: the user query
            results: list of retrieval results (must have 'text' field)
            top_k: number of results to return after reranking
        
        Returns:
            Reranked list of results with updated scores.
        """
        if not results:
            return []
        
        # Prepare query-document pairs
        pairs = [[query, r["text"]] for r in results]
        
        # Score with cross-encoder
        scores = self.model.predict(pairs, batch_size=self.batch_size)
        
        # Attach cross-encoder scores
        for i, result in enumerate(results):
            result["rerank_score"] = float(scores[i])
            result["original_score"] = result.get("score", 0)
        
        # Sort by cross-encoder score (descending)
        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
        
        # Update score to be the rerank score
        for r in reranked:
            r["score"] = r["rerank_score"]
        
        return reranked[:top_k]
