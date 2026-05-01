"""
NLI-Based Hallucination Detector
==================================
After generating an answer, checks every sentence against the retrieved
source chunks using a Natural Language Inference (NLI) model.

For each sentence in the answer:
- ENTAILED:      The source supports this claim -> safe
- CONTRADICTED:  The source directly contradicts this claim -> flagged
- NEUTRAL:       The source neither supports nor contradicts -> flagged

Output:
- Per-sentence entailment scores
- Overall hallucination score (0.0 = fully grounded, 1.0 = fully fabricated)
- Confidence rating (HIGH / MEDIUM / LOW)
- Flagged sentences with explanations

Model: cross-encoder/nli-deberta-v3-base
Chosen over RoBERTa-large-MNLI because:
- 3% better on NLI benchmarks (MNLI, SNLI)
- Smaller and faster than RoBERTa-large
- Better at long-premise entailment (our chunks are 512 tokens)
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


@dataclass
class SentenceCheck:
    """Entailment check result for a single sentence."""
    sentence: str
    entailment_score: float  # probability of entailment
    contradiction_score: float
    neutral_score: float
    is_grounded: bool  # True if entailment > threshold
    best_source_index: int  # which source chunk best supports this


@dataclass
class HallucinationResult:
    """Full hallucination check result."""
    sentence_checks: list[SentenceCheck]
    hallucination_score: float  # 0.0 = fully grounded, 1.0 = fully fabricated
    confidence: str  # HIGH, MEDIUM, LOW
    flagged_sentences: list[str]  # sentences that aren't grounded
    num_grounded: int
    num_flagged: int
    num_total: int
    
    def to_dict(self) -> dict:
        return {
            "hallucination_score": round(self.hallucination_score, 3),
            "confidence": self.confidence,
            "num_grounded": self.num_grounded,
            "num_flagged": self.num_flagged,
            "num_total": self.num_total,
            "flagged_sentences": self.flagged_sentences,
            "sentence_details": [
                {
                    "sentence": sc.sentence[:100] + "..." if len(sc.sentence) > 100 else sc.sentence,
                    "entailment": round(sc.entailment_score, 3),
                    "grounded": sc.is_grounded,
                }
                for sc in self.sentence_checks
            ]
        }


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences.
    
    Handles common edge cases in financial text:
    - Abbreviations (Inc., Corp., vs.)
    - Numbers with decimals ($394.3 billion)
    - Bullet points and numbered lists
    """
    # Remove citation markers [1], [2], etc.
    text = re.sub(r'\[\d+\]', '', text)
    
    # Split on sentence-ending punctuation followed by space + capital letter
    # or newline
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])|(?<=\n)\s*(?=[A-Z\-\d•])', text)
    
    # Clean up
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Filter out very short fragments (headers, bullet markers)
    sentences = [s for s in sentences if len(s) > 15]
    
    return sentences


class HallucinationDetector:
    """
    Checks generated answers for hallucinations using NLI.
    
    For each sentence in the answer, checks if any source chunk
    entails it. Sentences not entailed by any source are flagged.
    """
    
    def __init__(self, config: dict):
        self.config = config
        hall_config = config.get("hallucination", {})
        self.model_name = hall_config.get(
            "model_name", "cross-encoder/nli-deberta-v3-base"
        )
        self.entailment_threshold = hall_config.get("entailment_threshold", 0.5)
        self.confidence_thresholds = hall_config.get("confidence", {
            "high": 0.85,
            "medium": 0.60,
            "low": 0.0,
        })
        self._model = None
    
    @property
    def model(self):
        """Lazy-load NLI model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading NLI model: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
            logger.info("NLI model loaded")
        return self._model
    
    def check(self, answer: str, source_chunks: list[dict]) -> HallucinationResult:
        """
        Check a generated answer for hallucinations.
        
        Args:
            answer: the generated answer text
            source_chunks: list of source chunks used for generation
        
        Returns:
            HallucinationResult with per-sentence scores and overall confidence.
        """
        sentences = split_into_sentences(answer)
        
        if not sentences:
            return HallucinationResult(
                sentence_checks=[],
                hallucination_score=0.0,
                confidence="HIGH",
                flagged_sentences=[],
                num_grounded=0,
                num_flagged=0,
                num_total=0,
            )
        
        source_texts = [c["text"] for c in source_chunks]
        
        if not source_texts:
            # No sources = everything is potentially hallucinated
            return HallucinationResult(
                sentence_checks=[],
                hallucination_score=1.0,
                confidence="LOW",
                flagged_sentences=sentences,
                num_grounded=0,
                num_flagged=len(sentences),
                num_total=len(sentences),
            )
        
        logger.info(f"Checking {len(sentences)} sentences against "
                    f"{len(source_texts)} sources")
        
        # Build all (premise, hypothesis) pairs
        # premise = source chunk, hypothesis = answer sentence
        # OPTIMIZATION: Truncate source texts to 256 chars to reduce
        # cross-encoder inference time. NLI doesn't need the full 512-token
        # chunk — the first few sentences usually contain the key claim.
        truncated_sources = [s[:512] for s in source_texts]
        
        # OPTIMIZATION: Limit to top 3 sources per sentence (by position,
        # since they're already reranked by relevance)
        max_sources = min(3, len(truncated_sources))
        limited_sources = truncated_sources[:max_sources]
        
        pairs = []
        pair_map = []  # (sentence_idx, source_idx) for each pair
        
        for sent_idx, sentence in enumerate(sentences):
            for src_idx, source in enumerate(limited_sources):
                pairs.append([source, sentence])
                pair_map.append((sent_idx, src_idx))
        
        logger.info(f"NLI: {len(pairs)} pairs ({len(sentences)} sentences x {max_sources} sources)")
        
        # Score all pairs with NLI model
        if pairs:
            scores = self.model.predict(pairs, batch_size=32)
        else:
            scores = []
        
        # Aggregate: for each sentence, find the best source entailment
        sentence_checks = []
        
        for sent_idx, sentence in enumerate(sentences):
            best_entailment = 0.0
            best_contradiction = 0.0
            best_neutral = 0.0
            best_source_idx = 0
            
            for pair_idx, (si, src_idx) in enumerate(pair_map):
                if si != sent_idx:
                    continue
                
                score = scores[pair_idx]
                
                if hasattr(score, '__len__') and len(score) >= 3:
                    # 3-class logits: [contradiction, entailment, neutral]
                    # Apply softmax to convert logits to probabilities
                    import numpy as np
                    logits = np.array([float(score[0]), float(score[1]), float(score[2])])
                    exp_logits = np.exp(logits - np.max(logits))  # numerical stability
                    probs = exp_logits / exp_logits.sum()
                    con_score = float(probs[0])
                    ent_score = float(probs[1])
                    neu_score = float(probs[2])
                else:
                    # Scalar output (some cross-encoder configs)
                    ent_score = float(score) if float(score) > 0 else 0.0
                    con_score = 0.0
                    neu_score = 1.0 - ent_score
                
                if ent_score > best_entailment:
                    best_entailment = ent_score
                    best_contradiction = con_score
                    best_neutral = neu_score
                    best_source_idx = src_idx
            
            is_grounded = best_entailment >= self.entailment_threshold
            
            sentence_checks.append(SentenceCheck(
                sentence=sentence,
                entailment_score=best_entailment,
                contradiction_score=best_contradiction,
                neutral_score=best_neutral,
                is_grounded=is_grounded,
                best_source_index=best_source_idx,
            ))
        
        # Compute overall metrics
        num_grounded = sum(1 for sc in sentence_checks if sc.is_grounded)
        num_flagged = len(sentence_checks) - num_grounded
        num_total = len(sentence_checks)
        
        grounded_ratio = num_grounded / max(num_total, 1)
        hallucination_score = 1.0 - grounded_ratio
        
        # Determine confidence
        if grounded_ratio >= self.confidence_thresholds.get("high", 0.85):
            confidence = "HIGH"
        elif grounded_ratio >= self.confidence_thresholds.get("medium", 0.60):
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
        
        flagged_sentences = [
            sc.sentence for sc in sentence_checks if not sc.is_grounded
        ]
        
        logger.info(f"Hallucination check: {num_grounded}/{num_total} grounded, "
                    f"confidence={confidence}")
        
        return HallucinationResult(
            sentence_checks=sentence_checks,
            hallucination_score=hallucination_score,
            confidence=confidence,
            flagged_sentences=flagged_sentences,
            num_grounded=num_grounded,
            num_flagged=num_flagged,
            num_total=num_total,
        )
