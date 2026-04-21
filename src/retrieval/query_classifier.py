"""
Query Classifier
=================
Two-stage classification of user queries into 4 types:
  - FACTOID:     specific fact/number ("What was Apple's revenue in 2023?")
  - ANALYTICAL:  explanatory/why question ("Explain Tesla's risk factors")
  - COMPARATIVE: comparing entities ("Compare Apple vs Microsoft revenue")
  - AMBIGUOUS:   vague or unclear ("Tell me about Tesla")

Stage 1: Rule-based regex patterns (handles ~70% of queries, zero latency)
Stage 2: Zero-shot classification fallback for the remaining 30%

Why two stages? Rule-based is instant and deterministic. But users phrase
things unpredictably — "I want to know about the revenue situation" doesn't
match any factoid pattern but IS a factoid question. The zero-shot fallback
catches these edge cases.
"""

import re
from enum import Enum
from dataclasses import dataclass
from typing import Optional

from loguru import logger


class QueryType(str, Enum):
    FACTOID = "factoid"
    ANALYTICAL = "analytical"
    COMPARATIVE = "comparative"
    AMBIGUOUS = "ambiguous"


@dataclass
class ClassifiedQuery:
    """Result of query classification."""
    original_query: str
    query_type: QueryType
    confidence: float
    classification_method: str  # "rule_based" or "zero_shot"
    sub_queries: list[str] = None  # for comparative: decomposed sub-queries
    suggested_queries: list[str] = None  # for ambiguous: clarification suggestions
    
    def __post_init__(self):
        if self.sub_queries is None:
            self.sub_queries = []
        if self.suggested_queries is None:
            self.suggested_queries = []


# ── Rule-based Patterns ──
# Ordered by specificity: comparative first (most distinctive patterns),
# then factoid, then analytical. Ambiguous is the default fallback.

COMPARATIVE_PATTERNS = [
    r"\bcompar[ei]",         # compare, comparing, comparison
    r"\bvs\.?\b",            # vs, vs.
    r"\bversus\b",
    r"\bdifference\s+between\b",
    r"\bhow\s+(?:do|does|did)\s+\w+\s+(?:and|vs)",
    r"\bwhich\s+(?:company|one|is\s+better)",
    r"\b(?:better|worse|larger|smaller|higher|lower)\s+than\b",
    r"\bside\s+by\s+side\b",
    r"\bboth\s+\w+\s+and\b",
]

FACTOID_PATTERNS = [
    r"\bwhat\s+(?:was|is|were|are)\b",
    r"\bhow\s+much\b",
    r"\bhow\s+many\b",
    r"\bwhat\s+(?:percentage|percent|amount|number|figure|total|value)\b",
    r"\btell\s+me\s+the\s+(?:exact|specific)\b",
    r"\bwhat\s+did\s+\w+\s+report\b",
    r"\b(?:revenue|income|profit|loss|eps|earnings|sales|margin|debt|assets)\b.*\b\d{4}\b",
    r"\b\d{4}\b.*\b(?:revenue|income|profit|loss|eps|earnings|sales|margin)\b",
    r"\bhow\s+(?:big|large|small)\s+(?:is|was)\b",
    r"\bwhat\s+is\s+the\s+(?:market\s+cap|stock\s+price|share\s+price)\b",
    r"\bin\s+(?:FY|fiscal\s+year)\s*\d{4}\b",
]

ANALYTICAL_PATTERNS = [
    r"\bwhy\b",
    r"\bexplain\b",
    r"\banalyze\b",
    r"\bdescribe\b",
    r"\bwhat\s+(?:factors|reasons|causes)\b",
    r"\bhow\s+does\s+\w+\s+(?:work|operate|function)\b",
    r"\bwhat\s+(?:is|are)\s+the\s+(?:main|key|primary|major)\b",
    r"\bwhat\s+(?:risks?|challenges?|threats?|opportunities?)\b",
    r"\bsummarize\b",
    r"\boverview\b",
    r"\bwhat\s+(?:drove|caused|led\s+to|contributed)\b",
    r"\bbreak\s*down\b",
    r"\bwhat\s+is\s+\w+'?s?\s+(?:strategy|approach|plan)\b",
]

# Ambiguous patterns (explicitly vague queries)
AMBIGUOUS_PATTERNS = [
    r"^tell\s+me\s+about\s+\w+$",
    r"^(?:info|information)\s+(?:on|about)\b",
    r"^(?:what|anything)\s+about\b",
    r"^.{1,15}$",  # very short queries (< 15 chars) are likely ambiguous
]

# Company tickers/names for comparative decomposition
KNOWN_COMPANIES = {
    "apple": "AAPL", "aapl": "AAPL",
    "microsoft": "MSFT", "msft": "MSFT",
    "google": "GOOGL", "alphabet": "GOOGL", "googl": "GOOGL",
    "tesla": "TSLA", "tsla": "TSLA",
    "amazon": "AMZN", "amzn": "AMZN",
}


def classify_rule_based(query: str) -> Optional[ClassifiedQuery]:
    """
    Attempt to classify query using regex pattern matching.
    Returns None if no confident match is found.
    """
    q_lower = query.lower().strip()
    
    # Check comparative first (most distinctive patterns)
    for pattern in COMPARATIVE_PATTERNS:
        if re.search(pattern, q_lower):
            return ClassifiedQuery(
                original_query=query,
                query_type=QueryType.COMPARATIVE,
                confidence=0.90,
                classification_method="rule_based",
                sub_queries=decompose_comparative(query),
            )
    
    # Check factoid
    for pattern in FACTOID_PATTERNS:
        if re.search(pattern, q_lower):
            return ClassifiedQuery(
                original_query=query,
                query_type=QueryType.FACTOID,
                confidence=0.85,
                classification_method="rule_based",
            )
    
    # Check analytical
    for pattern in ANALYTICAL_PATTERNS:
        if re.search(pattern, q_lower):
            return ClassifiedQuery(
                original_query=query,
                query_type=QueryType.ANALYTICAL,
                confidence=0.85,
                classification_method="rule_based",
            )
    
    # Check explicit ambiguous patterns
    for pattern in AMBIGUOUS_PATTERNS:
        if re.search(pattern, q_lower):
            return ClassifiedQuery(
                original_query=query,
                query_type=QueryType.AMBIGUOUS,
                confidence=0.80,
                classification_method="rule_based",
            )
    
    # No confident rule-based match
    return None


def decompose_comparative(query: str) -> list[str]:
    """
    Decompose a comparative query into sub-queries.
    
    "Compare Apple and Microsoft revenue" ->
    ["What is Apple's revenue?", "What is Microsoft's revenue?"]
    """
    q_lower = query.lower()
    
    # Find mentioned companies
    mentioned = []
    for name, ticker in KNOWN_COMPANIES.items():
        if name in q_lower and ticker not in [t for _, t in mentioned]:
            mentioned.append((name, ticker))
    
    if len(mentioned) < 2:
        # Can't decompose without 2+ companies
        return [query]
    
    # Extract the topic (remove company names and compare/vs keywords)
    topic = q_lower
    for name, _ in mentioned:
        topic = topic.replace(name, "")
    topic = re.sub(r"\b(?:compare|comparing|comparison|vs\.?|versus|between|and)\b", "", topic)
    topic = re.sub(r"\s+", " ", topic).strip()
    
    if not topic:
        topic = "key financial metrics"
    
    # Generate sub-queries
    sub_queries = []
    for name, ticker in mentioned[:2]:  # limit to 2 companies
        sub_queries.append(f"What is {name.title()}'s {topic}?")
    
    return sub_queries


class QueryClassifier:
    """
    Two-stage query classifier.
    
    Stage 1: Rule-based (instant, deterministic)
    Stage 2: Zero-shot classification (for ambiguous cases)
    """
    
    def __init__(self, config: dict):
        self.config = config
        self._zero_shot_pipeline = None
    
    @property
    def zero_shot_pipeline(self):
        """Lazy-load zero-shot classifier (heavy model)."""
        if self._zero_shot_pipeline is None:
            from transformers import pipeline
            model_name = self.config.get("query_classifier", {}).get(
                "zero_shot_model", "facebook/bart-large-mnli"
            )
            logger.info(f"Loading zero-shot classifier: {model_name}")
            self._zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model=model_name,
                device=-1  # CPU
            )
            logger.info("Zero-shot classifier loaded")
        return self._zero_shot_pipeline
    
    def classify(self, query: str) -> ClassifiedQuery:
        """
        Classify a query into one of 4 types.
        
        Tries rule-based first. Falls back to zero-shot if no match.
        """
        # Stage 1: Rule-based
        result = classify_rule_based(query)
        if result is not None:
            logger.debug(f"Rule-based classification: {result.query_type.value} "
                        f"(confidence={result.confidence:.2f})")
            return result
        
        # Stage 2: Zero-shot fallback
        logger.debug("No rule-based match, using zero-shot classifier")
        return self._classify_zero_shot(query)
    
    def _classify_zero_shot(self, query: str) -> ClassifiedQuery:
        """
        Classify using zero-shot classification model.
        
        Candidate labels are descriptions (not just type names) because
        zero-shot models work better with natural language descriptions.
        """
        candidate_labels = [
            "a question asking for a specific fact, number, or data point",
            "a question asking for analysis, explanation, or reasoning",
            "a question comparing two or more things",
            "a vague or unclear question that needs clarification",
        ]
        label_to_type = {
            candidate_labels[0]: QueryType.FACTOID,
            candidate_labels[1]: QueryType.ANALYTICAL,
            candidate_labels[2]: QueryType.COMPARATIVE,
            candidate_labels[3]: QueryType.AMBIGUOUS,
        }
        
        try:
            result = self.zero_shot_pipeline(query, candidate_labels)
            top_label = result["labels"][0]
            top_score = result["scores"][0]
            query_type = label_to_type[top_label]
        except Exception as e:
            logger.error(f"Zero-shot classification failed: {e}")
            # Default to ambiguous on failure
            query_type = QueryType.AMBIGUOUS
            top_score = 0.5
        
        classified = ClassifiedQuery(
            original_query=query,
            query_type=query_type,
            confidence=top_score,
            classification_method="zero_shot",
        )
        
        # If comparative, decompose
        if query_type == QueryType.COMPARATIVE:
            classified.sub_queries = decompose_comparative(query)
        
        logger.debug(f"Zero-shot classification: {query_type.value} "
                     f"(confidence={top_score:.2f})")
        
        return classified
