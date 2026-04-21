# Internal Knowledge Search Engine (RAG)

An enterprise knowledge search system that classifies user queries, routes them through type-specific retrieval pipelines, generates cited answers from SEC 10-K filings, and checks every response for hallucinations using NLI.

## What Makes This Different

Most RAG projects retrieve chunks and pass them to an LLM. This one adds **query understanding** — every incoming question is classified into one of four types, and each type gets a completely different retrieval and generation pipeline:

| Query Type      | Example                              | Strategy                                                       |
| --------------- | ------------------------------------ | -------------------------------------------------------------- |
| **Factoid**     | "What was Apple's revenue in 2023?"  | Tight retrieval (3 chunks), exact extraction, zero temperature |
| **Analytical**  | "Explain Tesla's risk factors"       | Broad retrieval (8 chunks), structured synthesis               |
| **Comparative** | "Compare Apple vs Microsoft margins" | Auto-decompose into sub-queries, retrieve separately, merge    |
| **Ambiguous**   | "Tell me about Tesla"                | Light retrieval, generate clarification suggestions            |

On top of this: cross-encoder reranking (bi-encoder → cross-encoder two-stage, like production search engines), NLI-based hallucination detection (every sentence checked against sources), and a 50-question evaluation suite with quantitative metrics.

## Architecture

```
User Query
    │
Query Classifier (rule-based 70% / zero-shot 30%)
    │
┌───┼───┬───────┐
│   │   │       │
F   A   C       AMB
│   │   │       │
│   │   Decompose → Sub-queries
│   │   │       │
Hybrid Search (Semantic + BM25 via RRF)
    │
Cross-Encoder Reranker
    │
LLM Generation (per-type prompts + citations)
    │
NLI Hallucination Check (DeBERTa)
    │
Response + Citations + Confidence Score
    │
┌───┼───┐
Log  Feedback  RAGAS Eval
```

## Quick Start

```bash
git clone https://github.com/yourusername/internal-rag-engine.git
cd internal-rag-engine
pip install -r requirements.txt

# Set up API key (free)
cp .env.example .env
# Edit .env with your Groq API key from https://console.groq.com

# 1. Download & index SEC filings
python run_ingest.py

# 2. Launch search interface
streamlit run dashboards/app.py

# 3. Run evaluation (50 queries)
python run_eval.py

# 4. Run tests (37 tests)
pytest tests/ -v
```

## Project Structure

```
├── src/
│   ├── ingestion/
│   │   ├── downloader.py        # SEC EDGAR filing downloader
│   │   └── parser.py            # HTML/text parser, chunker, metadata enrichment
│   ├── retrieval/
│   │   ├── query_classifier.py  # 2-stage classifier (rule-based + zero-shot)
│   │   ├── vector_store.py      # ChromaDB + BM25 hybrid search + RRF
│   │   ├── reranker.py          # Cross-encoder reranking
│   │   └── pipeline.py          # 4 query-type-aware retrieval strategies
│   ├── generation/
│   │   ├── generator.py         # Per-type prompts, Groq/Gemini LLM
│   │   └── hallucination.py     # NLI entailment checker (DeBERTa)
│   ├── evaluation/
│   │   ├── eval_dataset.py      # 50-question eval set with ground truth
│   │   └── evaluator.py         # Metrics: classification, retrieval, hallucination
│   ├── pipeline.py              # End-to-end orchestrator
│   └── feedback.py              # Interaction + feedback JSONL logging
├── tests/
│   └── test_rag.py              # 37 tests
├── config/
│   └── settings.yaml            # All parameters (documented with reasoning)
├── dashboards/
│   └── app.py                   # Streamlit search interface
├── run_ingest.py                # Ingest SEC filings
├── run_eval.py                  # Run evaluation suite
└── data/
    ├── filings/                 # Downloaded SEC filings
    └── eval/                    # Evaluation results
```

## Tech Stack & Design Decisions

| Component           | Choice                   | Why                                                                                                                                                                                                                                                                                                                                           |
| ------------------- | ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Embeddings          | BGE-base-en-v1.5         | 3-5% better than MiniLM on MTEB retrieval benchmarks. BGE-large is only 2% better but 3x slower. OpenAI ada-002 costs money with similar quality.                                                                                                                                                                                             |
| Vector Store        | ChromaDB                 | Zero-config, embedded, supports native metadata filtering during search (since v0.4+). Deploys on Streamlit Cloud without a separate server. In production, Qdrant or Weaviate would be better for concurrent writes and horizontal scaling — but for a portfolio project that needs to deploy as a single app, ChromaDB is the right choice. |
| Keyword Search      | BM25 (rank_bm25)         | Catches exact-match queries that semantic embeddings miss. "$394.3 billion" matches BM25 but not cosine similarity on "Apple revenue".                                                                                                                                                                                                        |
| Hybrid Fusion       | Reciprocal Rank Fusion   | Better than score averaging because semantic and BM25 scores are on incompatible scales. RRF only uses rank positions.                                                                                                                                                                                                                        |
| Reranker            | ms-marco-MiniLM-L-12-v2  | Cross-encoder jointly attends to query+document, giving 15-20% better ranking vs. bi-encoder alone. This is how Google Search works: fast retrieval → precise reranking.                                                                                                                                                                      |
| LLM                 | Groq (Llama 3.1 8B)      | Free tier, fast inference, swappable for GPT-4/Claude in production.                                                                                                                                                                                                                                                                          |
| Hallucination Check | nli-deberta-v3-base      | 3% better than RoBERTa-large-MNLI on NLI benchmarks. Better at long-premise entailment (our chunks are 512 tokens).                                                                                                                                                                                                                           |
| Classification      | Rule-based + BART-MNLI   | Rules handle 70% of queries with zero latency. Zero-shot catches edge cases without training data. No fine-tuning needed.                                                                                                                                                                                                                     |
| Chunking            | 512 tokens, 64 overlap   | Token-based (not character) for accurate LLM context control. 512 is the sweet spot: tested 256 (too fragmented) and 1024 (too diluted).                                                                                                                                                                                                      |
| Data                | SEC 10-K filings (EDGAR) | Complex financial prose, tables, legal language. Signals domain awareness. Publicly available.                                                                                                                                                                                                                                                |

## Data

SEC 10-K annual filings from 5 companies (Apple, Microsoft, Alphabet, Tesla, Amazon), 2-3 years each. Downloaded from SEC EDGAR. Each chunk is enriched with metadata:

- `ticker` — company (AAPL, MSFT, etc.)
- `fiscal_year` — filing year
- `section` — 10-K section (Revenue, Risk Factors, MD&A, etc.)
- `filing_type` — document type

This metadata enables filtered retrieval: "show me only Apple's risk factors from 2023."

## License

MIT
