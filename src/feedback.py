"""
Feedback & Interaction Logger
==============================
Logs every interaction for analysis:
- Query, classified type, retrieved chunks, answer, latency
- Implicit feedback signals (reformulation = retrieval failure)
- Explicit feedback (thumbs up/down)

Weekly analysis identifies:
- Topics with high reformulation rates
- Query types that underperform
- Gaps where more documents are needed
"""

import os
import json
import time
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

from loguru import logger


@dataclass
class InteractionLog:
    """Complete record of a single query-answer interaction."""
    interaction_id: str
    timestamp: str
    query: str
    query_type: str
    classification_method: str
    classification_confidence: float
    num_chunks_retrieved: int
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    answer_length: int
    hallucination_score: float
    confidence: str
    model: str
    cost_estimate: float
    filters_used: Optional[dict] = None
    sub_queries: Optional[list] = None
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FeedbackLog:
    """User feedback on an interaction."""
    interaction_id: str
    timestamp: str
    feedback_type: str  # "thumbs_up", "thumbs_down", "reformulation"
    original_query: Optional[str] = None
    reformulated_query: Optional[str] = None
    comment: Optional[str] = None
    
    def to_dict(self) -> dict:
        return asdict(self)


class FeedbackLogger:
    """Manages interaction and feedback logging."""
    
    def __init__(self, config: dict):
        self.config = config
        log_config = config.get("logging", {})
        self.interaction_log_path = log_config.get(
            "interaction_log", "logs/interactions.jsonl"
        )
        self.feedback_log_path = log_config.get(
            "feedback_log", "logs/feedback.jsonl"
        )
        
        os.makedirs(os.path.dirname(self.interaction_log_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.feedback_log_path), exist_ok=True)
    
    def log_interaction(self, interaction: InteractionLog):
        """Append interaction to JSONL log."""
        with open(self.interaction_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(interaction.to_dict(), default=str) + "\n")
        logger.debug(f"Logged interaction {interaction.interaction_id}")
    
    def log_feedback(self, feedback: FeedbackLog):
        """Append feedback to JSONL log."""
        with open(self.feedback_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(feedback.to_dict(), default=str) + "\n")
        logger.info(f"Logged feedback for {feedback.interaction_id}: "
                    f"{feedback.feedback_type}")
    
    def load_interactions(self) -> list[dict]:
        """Load all interaction logs."""
        if not os.path.exists(self.interaction_log_path):
            return []
        
        interactions = []
        with open(self.interaction_log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        interactions.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return interactions
    
    def load_feedback(self) -> list[dict]:
        """Load all feedback logs."""
        if not os.path.exists(self.feedback_log_path):
            return []
        
        feedback = []
        with open(self.feedback_log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        feedback.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return feedback
    
    def get_analytics(self) -> dict:
        """
        Compute analytics from interaction logs.
        
        Returns summary stats useful for identifying gaps and improvements.
        """
        interactions = self.load_interactions()
        feedback = self.load_feedback()
        
        if not interactions:
            return {"total_queries": 0}
        
        import pandas as pd
        
        df = pd.DataFrame(interactions)
        fb_df = pd.DataFrame(feedback) if feedback else pd.DataFrame()
        
        analytics = {
            "total_queries": len(df),
            "avg_latency_ms": round(df["total_latency_ms"].mean(), 1),
            "avg_hallucination_score": round(df["hallucination_score"].mean(), 3),
            "avg_cost": round(df["cost_estimate"].mean(), 4),
            "query_type_distribution": df["query_type"].value_counts().to_dict(),
            "classification_method_distribution": df["classification_method"].value_counts().to_dict(),
            "confidence_distribution": df["confidence"].value_counts().to_dict(),
            "avg_latency_by_type": df.groupby("query_type")["total_latency_ms"].mean().round(1).to_dict(),
            "avg_hallucination_by_type": df.groupby("query_type")["hallucination_score"].mean().round(3).to_dict(),
        }
        
        if not fb_df.empty:
            analytics["feedback_distribution"] = fb_df["feedback_type"].value_counts().to_dict()
            analytics["reformulation_rate"] = round(
                len(fb_df[fb_df["feedback_type"] == "reformulation"]) / max(len(df), 1), 3
            )
        
        return analytics
