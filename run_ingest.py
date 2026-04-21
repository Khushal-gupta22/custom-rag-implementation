"""
Run Ingestion Pipeline
=======================
Downloads SEC filings, parses them, chunks, and indexes.

Usage:
    python run_ingest.py                  # Full pipeline
    python run_ingest.py --skip-download  # Parse + index only
    python run_ingest.py --reindex        # Force reindex
"""

import sys
import os
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loguru import logger


def main():
    parser = argparse.ArgumentParser(description="Ingest SEC filings into vector store")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip downloading, use existing files")
    parser.add_argument("--reindex", action="store_true",
                        help="Force reindex all chunks")
    parser.add_argument("--config", default="config/settings.yaml",
                        help="Config file path")
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Step 1: Download
    if not args.skip_download:
        logger.info("=== STEP 1: Downloading SEC filings ===")
        from src.ingestion.downloader import download_filings
        downloaded = download_filings(args.config)
        logger.info(f"Downloaded {len(downloaded)} filings")
    else:
        logger.info("=== STEP 1: Skipping download ===")
    
    # Step 2: Parse and chunk
    logger.info("=== STEP 2: Parsing and chunking ===")
    from src.ingestion.parser import process_all_filings, save_chunks
    chunks = process_all_filings(config_path=args.config)
    
    if not chunks:
        logger.error("No chunks generated. Check if filings exist in data/filings/")
        sys.exit(1)
    
    save_chunks(chunks)
    logger.info(f"Generated {len(chunks)} chunks")
    
    # Step 3: Index
    logger.info("=== STEP 3: Indexing into vector store ===")
    from src.retrieval.vector_store import VectorStore
    store = VectorStore(config)
    store.index_chunks(chunks, force_reindex=args.reindex)
    
    logger.info("=== INGESTION COMPLETE ===")
    logger.info(f"Total chunks: {len(chunks)}")
    logger.info(f"Companies: {set(c.ticker for c in chunks)}")
    logger.info(f"Vector store: {store.collection.count()} documents")


if __name__ == "__main__":
    main()
