"""
RAG Pipeline Orchestrator
==========================
End-to-end pipeline that ties together all components:
Query -> Classify -> Route -> Retrieve -> Rerank -> Generate -> Check -> Respond

This is the main entry point for answering queries.
"""

import os
import time
import uuid
import yaml
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from src.retrieval.query_classifier import QueryClassifier, QueryType, ClassifiedQuery
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.pipeline import RetrievalPipeline
from src.generation.generator import AnswerGenerator, GenerationResult
from src.generation.hallucination import HallucinationDetector, HallucinationResult
from src.feedback import FeedbackLogger, InteractionLog


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""
    interaction_id: str
    query: str
    query_type: str
    classification_confidence: float
    classification_method: str
    answer: str
    citations: list[dict]
    hallucination_score: float
    confidence: str  # HIGH, MEDIUM, LOW
    flagged_sentences: list[str]
    num_sources: int
    model: str
    cost_estimate: float
    total_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    sub_queries: list[str] = field(default_factory=list)
    suggested_queries: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "interaction_id": self.interaction_id,
            "query": self.query,
            "query_type": self.query_type,
            "classification_confidence": round(self.classification_confidence, 3),
            "classification_method": self.classification_method,
            "answer": self.answer,
            "citations": self.citations,
            "hallucination_score": round(self.hallucination_score, 3),
            "confidence": self.confidence,
            "flagged_sentences": self.flagged_sentences,
            "num_sources": self.num_sources,
            "model": self.model,
            "cost_estimate": round(self.cost_estimate, 4),
            "total_latency_ms": round(self.total_latency_ms, 1),
            "sub_queries": self.sub_queries,
        }


class RAGPipeline:
    """
    Main RAG pipeline orchestrator.
    
    Usage:
        pipeline = RAGPipeline("config/settings.yaml")
        response = pipeline.query("What was Apple's revenue in 2023?")
    """
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        logger.info("Initializing RAG pipeline...")
        
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components (lazy-loaded where possible)
        self.query_classifier = QueryClassifier(self.config)
        self.vector_store = VectorStore(self.config)
        self.reranker = CrossEncoderReranker(self.config)
        self.retrieval_pipeline = RetrievalPipeline(
            self.vector_store, self.reranker, self.config
        )
        self.generator = AnswerGenerator(self.config)
        self.hallucination_detector = HallucinationDetector(self.config)
        self.feedback_logger = FeedbackLogger(self.config)
        
        logger.info("RAG pipeline initialized")
    
    def query(self, query: str, filters: Optional[dict] = None) -> RAGResponse:
        """
        Process a user query through the full RAG pipeline.
        
        Args:
            query: the user's question
            filters: optional metadata filters (e.g., {"ticker": "AAPL"})
        
        Returns:
            RAGResponse with answer, citations, confidence, and metadata
        """
        start_time = time.time()
        interaction_id = str(uuid.uuid4())[:8]
        
        logger.info(f"[{interaction_id}] Processing query: {query[:80]}...")
        
        # ── Step 1: Classify ──
        classified = self.query_classifier.classify(query)
        logger.info(f"[{interaction_id}] Classified as {classified.query_type.value} "
                    f"(confidence={classified.confidence:.2f}, "
                    f"method={classified.classification_method})")
        
        # ── Step 2: Retrieve ──
        retrieval_start = time.time()
        retrieved_chunks = self.retrieval_pipeline.retrieve(classified, filters)
        retrieval_latency = (time.time() - retrieval_start) * 1000
        
        logger.info(f"[{interaction_id}] Retrieved {len(retrieved_chunks)} chunks "
                    f"in {retrieval_latency:.0f}ms")
        
        # ── Step 3: Generate ──
        generation_start = time.time()
        gen_result = self.generator.generate(
            query, classified.query_type.value, retrieved_chunks
        )
        generation_latency = (time.time() - generation_start) * 1000
        
        logger.info(f"[{interaction_id}] Generated answer "
                    f"({len(gen_result.answer)} chars) in {generation_latency:.0f}ms")
        
        # ── Step 4: Hallucination Check ──
        hall_result = self.hallucination_detector.check(
            gen_result.answer, retrieved_chunks
        )
        
        logger.info(f"[{interaction_id}] Hallucination check: "
                    f"score={hall_result.hallucination_score:.2f}, "
                    f"confidence={hall_result.confidence}")
        
        total_latency = (time.time() - start_time) * 1000
        
        # ── Build Response ──
        response = RAGResponse(
            interaction_id=interaction_id,
            query=query,
            query_type=classified.query_type.value,
            classification_confidence=classified.confidence,
            classification_method=classified.classification_method,
            answer=gen_result.answer,
            citations=gen_result.citations,
            hallucination_score=hall_result.hallucination_score,
            confidence=hall_result.confidence,
            flagged_sentences=hall_result.flagged_sentences,
            num_sources=len(retrieved_chunks),
            model=gen_result.model,
            cost_estimate=gen_result.cost_estimate,
            total_latency_ms=total_latency,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            sub_queries=classified.sub_queries,
            suggested_queries=classified.suggested_queries,
        )
        
        # ── Log Interaction ──
        self.feedback_logger.log_interaction(InteractionLog(
            interaction_id=interaction_id,
            timestamp=datetime.now().isoformat(),
            query=query,
            query_type=classified.query_type.value,
            classification_method=classified.classification_method,
            classification_confidence=classified.confidence,
            num_chunks_retrieved=len(retrieved_chunks),
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            total_latency_ms=total_latency,
            answer_length=len(gen_result.answer),
            hallucination_score=hall_result.hallucination_score,
            confidence=hall_result.confidence,
            model=gen_result.model,
            cost_estimate=gen_result.cost_estimate,
            filters_used=filters,
            sub_queries=classified.sub_queries,
        ))
        
        logger.info(f"[{interaction_id}] Complete in {total_latency:.0f}ms")
        
        return response
    
    def index_documents(self, chunks=None, force_reindex: bool = False):
        """
        Index document chunks into the vector store.
        
        If chunks is None, loads from data/chunks.jsonl.
        """
        if chunks is None:
            from src.ingestion.parser import load_chunks
            chunks = load_chunks()
        
        self.vector_store.index_chunks(chunks, force_reindex=force_reindex)
        logger.info(f"Indexed {len(chunks)} chunks")
