"""
Run Evaluation
===============
Runs the RAG pipeline against the 50-question eval dataset.

Usage:
    python run_eval.py                  # Full eval (50 queries)
    python run_eval.py --max 10         # Quick eval (10 queries)
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger
from src.pipeline import RAGPipeline
from src.evaluation.evaluator import run_evaluation


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--max", type=int, default=None,
                        help="Max queries to evaluate")
    parser.add_argument("--config", default="config/settings.yaml",
                        help="Config file path")
    args = parser.parse_args()
    
    logger.info("Initializing pipeline for evaluation...")
    pipeline = RAGPipeline(args.config)
    
    logger.info("Running evaluation...")
    summary = run_evaluation(pipeline, max_queries=args.max)
    
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
