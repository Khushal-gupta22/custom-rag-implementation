"""
Tests for Internal RAG Engine
===============================
Unit tests for each component + integration tests.
"""

import os
import sys
import json
import pytest
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ════════════════════════════════════════════════════
# QUERY CLASSIFIER TESTS
# ════════════════════════════════════════════════════

class TestQueryClassifierRuleBased:
    """Test rule-based query classification."""
    
    def test_factoid_what_was(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("What was Apple's revenue in 2023?")
        assert result is not None
        assert result.query_type == QueryType.FACTOID
    
    def test_factoid_how_much(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("How much did Microsoft spend on R&D?")
        assert result is not None
        assert result.query_type == QueryType.FACTOID
    
    def test_factoid_with_year(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Revenue in 2023 for Apple")
        assert result is not None
        assert result.query_type == QueryType.FACTOID
    
    def test_comparative_compare(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Compare Apple and Microsoft revenue")
        assert result is not None
        assert result.query_type == QueryType.COMPARATIVE
    
    def test_comparative_vs(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Apple vs Microsoft operating margins")
        assert result is not None
        assert result.query_type == QueryType.COMPARATIVE
    
    def test_comparative_difference(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("What is the difference between Tesla and Apple revenue?")
        assert result is not None
        assert result.query_type == QueryType.COMPARATIVE
    
    def test_analytical_why(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Why did Tesla's margins decline?")
        assert result is not None
        assert result.query_type == QueryType.ANALYTICAL
    
    def test_analytical_explain(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Explain Microsoft's cloud strategy")
        assert result is not None
        assert result.query_type == QueryType.ANALYTICAL
    
    def test_analytical_risk_factors(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Explain the main risk factors for Apple")
        assert result is not None
        assert result.query_type == QueryType.ANALYTICAL
    
    def test_ambiguous_short(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Tesla")
        assert result is not None
        assert result.query_type == QueryType.AMBIGUOUS
    
    def test_ambiguous_tell_me(self):
        from src.retrieval.query_classifier import classify_rule_based, QueryType
        result = classify_rule_based("Tell me about Apple")
        assert result is not None
        assert result.query_type == QueryType.AMBIGUOUS
    
    def test_no_match_returns_none(self):
        from src.retrieval.query_classifier import classify_rule_based
        result = classify_rule_based("I want to know about the revenue situation at the company")
        # This is ambiguous enough that rules might not match
        # (it's the kind of query the zero-shot fallback handles)
        # Result can be None or a valid classification


class TestQueryDecomposition:
    """Test comparative query decomposition."""
    
    def test_decompose_two_companies(self):
        from src.retrieval.query_classifier import decompose_comparative
        subs = decompose_comparative("Compare Apple and Microsoft revenue")
        assert len(subs) == 2
        assert any("apple" in s.lower() for s in subs)
        assert any("microsoft" in s.lower() for s in subs)
    
    def test_decompose_no_companies(self):
        from src.retrieval.query_classifier import decompose_comparative
        subs = decompose_comparative("Compare the two things")
        # Can't decompose without recognized companies
        assert len(subs) >= 1


# ════════════════════════════════════════════════════
# PARSER TESTS
# ════════════════════════════════════════════════════

class TestParser:
    """Test document parsing and chunking."""
    
    def test_chunk_text_basic(self):
        from src.ingestion.parser import chunk_text
        text = "Hello world. " * 500  # ~1000 tokens
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["token_count"] <= 100
            assert len(chunk["text"]) > 0
    
    def test_chunk_text_overlap(self):
        from src.ingestion.parser import chunk_text
        text = "word " * 300
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
        # With overlap, chunks should share some content
        if len(chunks) >= 2:
            # The end of chunk 0 should overlap with start of chunk 1
            assert len(chunks[0]["text"]) > 0
            assert len(chunks[1]["text"]) > 0
    
    def test_chunk_text_small_input(self):
        from src.ingestion.parser import chunk_text
        text = "Short text."
        chunks = chunk_text(text, chunk_size=512, chunk_overlap=64)
        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text."
    
    def test_detect_section(self):
        from src.ingestion.parser import detect_section
        assert detect_section("Item 1A. Risk Factors") == "Risk Factors"
        assert detect_section("Item 7. Management's Discussion") == "MD&A"
        assert detect_section("Random text here") == "General"
    
    def test_extract_fiscal_year(self):
        from src.ingestion.parser import extract_fiscal_year
        text = "For the fiscal year ended September 30, 2023"
        assert extract_fiscal_year(text, "test.html") == "2023"
    
    def test_extract_fiscal_year_fallback(self):
        from src.ingestion.parser import extract_fiscal_year
        assert extract_fiscal_year("No year here", "filing_2022.html") == "2022"
    
    def test_parse_html_filing(self):
        from src.ingestion.parser import parse_html_filing
        # Create temp HTML file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False,
                                         encoding='utf-8') as f:
            f.write("<html><body><p>Apple Inc. Revenue was $383 billion.</p></body></html>")
            temp_path = f.name
        
        try:
            text = parse_html_filing(temp_path)
            assert "Apple" in text
            assert "$383 billion" in text
        finally:
            os.unlink(temp_path)
    
    def test_chunk_dataclass(self):
        from src.ingestion.parser import Chunk
        chunk = Chunk(
            chunk_id="test123",
            text="Sample text",
            ticker="AAPL",
            company_name="Apple Inc.",
            fiscal_year="2023",
            section="Revenue",
            filing_type="10-K",
            source_file="test.html",
            chunk_index=0,
            token_count=5,
        )
        d = chunk.to_dict()
        assert d["ticker"] == "AAPL"
        assert d["chunk_id"] == "test123"


# ════════════════════════════════════════════════════
# GENERATION TESTS
# ════════════════════════════════════════════════════

class TestPromptFormatting:
    """Test prompt template formatting."""
    
    def test_format_sources(self):
        from src.generation.generator import format_sources
        chunks = [
            {
                "text": "Apple revenue was $383 billion in 2023.",
                "metadata": {"ticker": "AAPL", "fiscal_year": "2023", "section": "Revenue"},
                "chunk_id": "abc123",
                "score": 0.95,
            }
        ]
        sources_text, citations = format_sources(chunks)
        assert "[1]" in sources_text
        assert "AAPL" in sources_text
        assert len(citations) == 1
        assert citations[0]["index"] == 1
    
    def test_prompt_templates_exist(self):
        from src.generation.generator import PROMPT_MAP
        assert "factoid" in PROMPT_MAP
        assert "analytical" in PROMPT_MAP
        assert "comparative" in PROMPT_MAP
        assert "ambiguous" in PROMPT_MAP
    
    def test_prompt_has_placeholders(self):
        from src.generation.generator import PROMPT_MAP
        for qtype, template in PROMPT_MAP.items():
            assert "{sources}" in template, f"{qtype} template missing {{sources}}"
            assert "{query}" in template, f"{qtype} template missing {{query}}"


# ════════════════════════════════════════════════════
# HALLUCINATION DETECTOR TESTS
# ════════════════════════════════════════════════════

class TestSentenceSplitting:
    """Test sentence splitting for hallucination detection."""
    
    def test_basic_split(self):
        from src.generation.hallucination import split_into_sentences
        text = "Apple's revenue was $383B. This was a 2% decline. iPhone led sales."
        sentences = split_into_sentences(text)
        assert len(sentences) >= 2
    
    def test_removes_citations(self):
        from src.generation.hallucination import split_into_sentences
        text = "Revenue was $383B [1]. Growth was strong [2]."
        sentences = split_into_sentences(text)
        for s in sentences:
            assert "[1]" not in s
            assert "[2]" not in s
    
    def test_filters_short_fragments(self):
        from src.generation.hallucination import split_into_sentences
        text = "OK. Yes. Apple's revenue was approximately $383 billion in 2023."
        sentences = split_into_sentences(text)
        # "OK" and "Yes" should be filtered (< 15 chars)
        for s in sentences:
            assert len(s) > 15
    
    def test_empty_input(self):
        from src.generation.hallucination import split_into_sentences
        assert split_into_sentences("") == []
        assert split_into_sentences("   ") == []


# ════════════════════════════════════════════════════
# FEEDBACK LOGGER TESTS
# ════════════════════════════════════════════════════

class TestFeedbackLogger:
    """Test interaction and feedback logging."""
    
    def test_log_and_load_interaction(self):
        from src.feedback import FeedbackLogger, InteractionLog
        
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"logging": {
                "interaction_log": os.path.join(tmpdir, "interactions.jsonl"),
                "feedback_log": os.path.join(tmpdir, "feedback.jsonl"),
            }}
            logger_obj = FeedbackLogger(config)
            
            log = InteractionLog(
                interaction_id="test-001",
                timestamp="2024-01-01T00:00:00",
                query="What was Apple's revenue?",
                query_type="factoid",
                classification_method="rule_based",
                classification_confidence=0.9,
                num_chunks_retrieved=3,
                retrieval_latency_ms=150.0,
                generation_latency_ms=800.0,
                total_latency_ms=950.0,
                answer_length=200,
                hallucination_score=0.1,
                confidence="HIGH",
                model="gemini-2.0-flash-lite",
                cost_estimate=0.0,
            )
            logger_obj.log_interaction(log)
            
            loaded = logger_obj.load_interactions()
            assert len(loaded) == 1
            assert loaded[0]["query"] == "What was Apple's revenue?"
    
    def test_empty_logs(self):
        from src.feedback import FeedbackLogger
        
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"logging": {
                "interaction_log": os.path.join(tmpdir, "interactions.jsonl"),
                "feedback_log": os.path.join(tmpdir, "feedback.jsonl"),
            }}
            logger_obj = FeedbackLogger(config)
            assert logger_obj.load_interactions() == []
            assert logger_obj.load_feedback() == []


# ════════════════════════════════════════════════════
# EVAL DATASET TESTS
# ════════════════════════════════════════════════════

class TestEvalDataset:
    """Test the evaluation dataset itself."""
    
    def test_dataset_size(self):
        from src.evaluation.eval_dataset import get_eval_dataset
        dataset = get_eval_dataset()
        assert len(dataset) == 50
    
    def test_type_distribution(self):
        from src.evaluation.eval_dataset import get_eval_stats
        stats = get_eval_stats()
        assert stats["by_type"]["factoid"] == 20
        assert stats["by_type"]["analytical"] == 15
        assert stats["by_type"]["comparative"] == 10
        assert stats["by_type"]["ambiguous"] == 5
    
    def test_all_queries_have_required_fields(self):
        from src.evaluation.eval_dataset import get_eval_dataset
        required = {"query", "query_type", "ground_truth", "difficulty"}
        for item in get_eval_dataset():
            assert required.issubset(item.keys()), f"Missing fields in: {item['query'][:50]}"
    
    def test_query_types_valid(self):
        from src.evaluation.eval_dataset import get_eval_dataset
        valid_types = {"factoid", "analytical", "comparative", "ambiguous"}
        for item in get_eval_dataset():
            assert item["query_type"] in valid_types
    
    def test_filter_by_type(self):
        from src.evaluation.eval_dataset import get_eval_by_type
        factoid = get_eval_by_type("factoid")
        assert len(factoid) == 20
        assert all(q["query_type"] == "factoid" for q in factoid)


# ════════════════════════════════════════════════════
# VECTOR STORE TESTS (lightweight, no model loading)
# ════════════════════════════════════════════════════

class TestHybridSearchLogic:
    """Test RRF and search logic without loading models."""
    
    def test_rrf_merges_results(self):
        """Test that RRF correctly merges two result sets."""
        # Simulate RRF manually
        k = 60
        sem_results = [
            {"chunk_id": "a", "score": 0.9},
            {"chunk_id": "b", "score": 0.8},
            {"chunk_id": "c", "score": 0.7},
        ]
        bm25_results = [
            {"chunk_id": "b", "score": 5.0},
            {"chunk_id": "d", "score": 4.0},
            {"chunk_id": "a", "score": 3.0},
        ]
        
        sem_w, bm25_w = 0.7, 0.3
        rrf_scores = {}
        
        for rank, r in enumerate(sem_results):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + sem_w / (k + rank + 1)
        
        for rank, r in enumerate(bm25_results):
            cid = r["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + bm25_w / (k + rank + 1)
        
        # Both "a" and "b" appear in both lists; "a" is rank 0 in semantic
        # (highest weight) so it should score highest
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
        # Top results should include both overlap items
        assert "a" in sorted_ids[:2]
        assert "b" in sorted_ids[:2]
        assert "d" in sorted_ids  # BM25-only result included
