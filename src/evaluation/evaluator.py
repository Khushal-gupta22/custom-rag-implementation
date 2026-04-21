"""
Evaluation Runner
==================
Runs the full RAG pipeline against the 50-question eval dataset
and computes metrics:

- Query classification accuracy
- Retrieval relevance (context precision / recall)
- Answer quality (faithfulness, relevancy)
- Hallucination detection accuracy
- Latency and cost per query type

Outputs a detailed results table and summary report.
"""

import os
import json
import time
from datetime import datetime
from typing import Optional

import pandas as pd
from loguru import logger

from src.evaluation.eval_dataset import get_eval_dataset, get_eval_stats
from src.pipeline import RAGPipeline, RAGResponse


def run_evaluation(pipeline: RAGPipeline,
                   output_dir: str = "data/eval",
                   max_queries: Optional[int] = None) -> dict:
    """
    Run the full evaluation suite.
    
    Args:
        pipeline: initialized RAG pipeline
        output_dir: where to save results
        max_queries: limit number of queries (for testing)
    
    Returns:
        Summary dict with all metrics
    """
    os.makedirs(output_dir, exist_ok=True)
    
    eval_data = get_eval_dataset()
    if max_queries:
        eval_data = eval_data[:max_queries]
    
    stats = get_eval_stats()
    logger.info(f"Running evaluation on {len(eval_data)} queries")
    logger.info(f"Dataset: {stats}")
    
    results = []
    
    for i, item in enumerate(eval_data):
        query = item["query"]
        expected_type = item["query_type"]
        expected_tickers = item.get("expected_tickers", [])
        
        logger.info(f"[{i+1}/{len(eval_data)}] {expected_type}: {query[:60]}...")
        
        try:
            start = time.time()
            response = pipeline.query(query)
            latency = (time.time() - start) * 1000
            
            # Classification accuracy
            type_correct = response.query_type == expected_type
            
            # Retrieval relevance: check if expected tickers appear in sources
            retrieved_tickers = set()
            for c in response.citations:
                if "ticker" in c:
                    retrieved_tickers.add(c["ticker"])
            
            ticker_recall = 0.0
            if expected_tickers:
                ticker_recall = len(
                    set(expected_tickers) & retrieved_tickers
                ) / len(expected_tickers)
            
            result = {
                "query": query,
                "expected_type": expected_type,
                "predicted_type": response.query_type,
                "type_correct": type_correct,
                "classification_method": response.classification_method,
                "classification_confidence": response.classification_confidence,
                "num_sources": response.num_sources,
                "expected_tickers": expected_tickers,
                "retrieved_tickers": list(retrieved_tickers),
                "ticker_recall": ticker_recall,
                "hallucination_score": response.hallucination_score,
                "confidence": response.confidence,
                "answer_length": len(response.answer),
                "total_latency_ms": latency,
                "retrieval_latency_ms": response.retrieval_latency_ms,
                "generation_latency_ms": response.generation_latency_ms,
                "cost_estimate": response.cost_estimate,
                "difficulty": item.get("difficulty", "unknown"),
                "answer_preview": response.answer[:200],
                "num_flagged": len(response.flagged_sentences),
            }
            results.append(result)
            
        except Exception as e:
            logger.error(f"Failed on query '{query}': {e}")
            results.append({
                "query": query,
                "expected_type": expected_type,
                "predicted_type": "error",
                "type_correct": False,
                "error": str(e),
                "difficulty": item.get("difficulty", "unknown"),
            })
    
    # Save raw results
    results_df = pd.DataFrame(results)
    results_path = os.path.join(output_dir, "eval_results.csv")
    results_df.to_csv(results_path, index=False)
    logger.info(f"Saved results to {results_path}")
    
    # Compute summary metrics
    summary = compute_summary(results_df)
    
    # Save summary
    summary_path = os.path.join(output_dir, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Saved summary to {summary_path}")
    
    # Print report
    print_report(summary)
    
    return summary


def compute_summary(df: pd.DataFrame) -> dict:
    """Compute summary metrics from evaluation results."""
    valid = df[df["predicted_type"] != "error"]
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_queries": len(df),
        "successful_queries": len(valid),
        "failed_queries": len(df) - len(valid),
    }
    
    if valid.empty:
        return summary
    
    # Classification accuracy
    summary["classification"] = {
        "overall_accuracy": round(valid["type_correct"].mean(), 3),
        "by_type": {},
    }
    for qtype in valid["expected_type"].unique():
        subset = valid[valid["expected_type"] == qtype]
        summary["classification"]["by_type"][qtype] = {
            "accuracy": round(subset["type_correct"].mean(), 3),
            "count": len(subset),
        }
    
    # Retrieval metrics
    has_tickers = valid[valid["ticker_recall"].notna()]
    summary["retrieval"] = {
        "avg_ticker_recall": round(has_tickers["ticker_recall"].mean(), 3) if not has_tickers.empty else 0,
        "avg_num_sources": round(valid["num_sources"].mean(), 1),
        "by_type": {},
    }
    for qtype in valid["expected_type"].unique():
        subset = valid[valid["expected_type"] == qtype]
        summary["retrieval"]["by_type"][qtype] = {
            "avg_ticker_recall": round(subset["ticker_recall"].mean(), 3),
            "avg_num_sources": round(subset["num_sources"].mean(), 1),
        }
    
    # Hallucination metrics
    summary["hallucination"] = {
        "avg_score": round(valid["hallucination_score"].mean(), 3),
        "confidence_distribution": valid["confidence"].value_counts().to_dict(),
        "by_type": {},
    }
    for qtype in valid["expected_type"].unique():
        subset = valid[valid["expected_type"] == qtype]
        summary["hallucination"]["by_type"][qtype] = {
            "avg_score": round(subset["hallucination_score"].mean(), 3),
        }
    
    # Latency metrics
    summary["latency"] = {
        "avg_total_ms": round(valid["total_latency_ms"].mean(), 1),
        "p50_total_ms": round(valid["total_latency_ms"].median(), 1),
        "p95_total_ms": round(valid["total_latency_ms"].quantile(0.95), 1),
        "by_type": {},
    }
    for qtype in valid["expected_type"].unique():
        subset = valid[valid["expected_type"] == qtype]
        summary["latency"]["by_type"][qtype] = {
            "avg_ms": round(subset["total_latency_ms"].mean(), 1),
        }
    
    # Cost metrics
    summary["cost"] = {
        "avg_per_query": round(valid["cost_estimate"].mean(), 4),
        "total": round(valid["cost_estimate"].sum(), 4),
        "by_type": {},
    }
    for qtype in valid["expected_type"].unique():
        subset = valid[valid["expected_type"] == qtype]
        summary["cost"]["by_type"][qtype] = {
            "avg": round(subset["cost_estimate"].mean(), 4),
        }
    
    return summary


def print_report(summary: dict):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 60)
    print("RAG PIPELINE EVALUATION REPORT")
    print("=" * 60)
    
    print(f"\nQueries: {summary['total_queries']} total, "
          f"{summary['successful_queries']} successful, "
          f"{summary['failed_queries']} failed")
    
    if "classification" in summary:
        print(f"\n--- Classification ---")
        print(f"Overall accuracy: {summary['classification']['overall_accuracy']:.1%}")
        for qtype, data in summary["classification"]["by_type"].items():
            print(f"  {qtype}: {data['accuracy']:.1%} ({data['count']} queries)")
    
    if "retrieval" in summary:
        print(f"\n--- Retrieval ---")
        print(f"Avg ticker recall: {summary['retrieval']['avg_ticker_recall']:.1%}")
        print(f"Avg sources per query: {summary['retrieval']['avg_num_sources']}")
    
    if "hallucination" in summary:
        print(f"\n--- Hallucination ---")
        print(f"Avg hallucination score: {summary['hallucination']['avg_score']:.3f}")
        print(f"Confidence distribution: {summary['hallucination']['confidence_distribution']}")
    
    if "latency" in summary:
        print(f"\n--- Latency ---")
        print(f"Avg: {summary['latency']['avg_total_ms']:.0f}ms | "
              f"P50: {summary['latency']['p50_total_ms']:.0f}ms | "
              f"P95: {summary['latency']['p95_total_ms']:.0f}ms")
    
    if "cost" in summary:
        print(f"\n--- Cost ---")
        print(f"Avg per query: ${summary['cost']['avg_per_query']:.4f}")
        print(f"Total eval cost: ${summary['cost']['total']:.4f}")
    
    print("\n" + "=" * 60)
