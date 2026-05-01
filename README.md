# Internal Knowledge Search Engine (RAG)

An enterprise search system that classifies user queries into 4 types, routes each through a specialized retrieval pipeline, generates cited answers from SEC 10-K filings, and verifies every response for hallucinations using NLI.

Built with BGE embeddings, ChromaDB, cross-encoder reranking, Groq (Llama 3.1), and DeBERTa NLI.

## What Makes This Different

Most RAG projects retrieve chunks and pass them to an LLM. This one adds **query understanding** — every incoming question is classified and routed through a completely different pipeline:

| Query Type | Example | Retrieval Strategy | Generation Style |
|---|---|---|---|
| **Factoid** | "What was Apple's revenue in 2023?" | Tight: 10 → 3 chunks via reranking | Exact extraction, zero temperature |
| **Analytical** | "Explain Tesla's risk factors" | Broad: 20 → 8 chunks | Structured synthesis, sections |
| **Comparative** | "Compare Apple vs Microsoft margins" | Decompose into sub-queries, retrieve separately, merge | Side-by-side table format |
| **Ambiguous** | "Tell me about Tesla" | Light: 5 → 3 chunks | Clarification suggestions |

**Additional layers:**
- **Hybrid search** — semantic (BGE) + keyword (BM25) combined via Reciprocal Rank Fusion
- **Cross-encoder reranking** — bi-encoder retrieval → cross-encoder precision (how Google Search works)
- **NLI hallucination detection** — every sentence checked against sources using DeBERTa entailment
- **50-question evaluation suite** — quantitative metrics per query type, not cherry-picked demos

## Architecture

```
User Query
    │
Query Classifier ──── Rule-based regex (70%) + Zero-shot BART-MNLI (30%)
    │
┌───┼───────┬───────────┐
│   │       │           │
F   A       C           AMB
│   │       │           │
│   │       Decompose   │
│   │       into sub-   │
│   │       queries     │
│   │       │           │
Hybrid Search (BGE semantic + BM25 keyword → RRF fusion)
    │
Cross-Encoder Reranker (ms-marco-MiniLM)
    │
LLM Generation (per-type prompt templates + citations)
    │
NLI Hallucination Check (DeBERTa v3)
    │
Response + Citations + Confidence + Flagged Sentences
    │
┌───┼───┐
Log  FB  Eval
```

## Quick Start

```bash
git clone https://github.com/yourusername/internal-rag-engine.git
cd internal-rag-engine
pip install -r requirements.txt

# Set up API key (free)
cp .env.example .env
# Edit .env with your Groq API key from https://console.groq.com

# 1. Download & index SEC filings (~15 min first time)
python run_ingest.py

# 2. Launch search interface
streamlit run dashboards/app.py

# 3. Run evaluation (50 queries)
python run_eval.py

# 4. Run tests (37 tests)
pytest tests/ -v
```

### Pipeline Options

```bash
python run_ingest.py --skip-download    # Re-parse + re-index without downloading
python run_ingest.py --reindex          # Force reindex all chunks
python run_eval.py --max 10             # Quick eval on first 10 queries
```

## Data

**SEC 10-K annual filings** from 5 companies downloaded from EDGAR:

| Company | Ticker | Filings | Chunks |
|---|---|---|---|
| Apple | AAPL | 2 (FY2024, FY2025) | 200 |
| Microsoft | MSFT | 2 | 313 |
| Alphabet | GOOGL | 2 | 329 |
| Tesla | TSLA | 2 | 362 |
| Amazon | AMZN | 2 | 268 |
| **Total** | | **10 filings** | **1,472 chunks** |

Each chunk carries metadata: `ticker`, `fiscal_year`, `section` (18 SEC sections detected: Risk Factors, MD&A, Financial Statements, etc.). This enables filtered retrieval — "show me only Apple's risk factors from 2024."

## Evaluation

50 hand-crafted test queries with ground truth answers:

| Type | Count | Difficulty Mix | What It Tests |
|---|---|---|---|
| Factoid | 20 | 8 easy, 8 medium, 4 hard | Exact fact extraction, citation accuracy |
| Analytical | 15 | 1 easy, 9 medium, 5 hard | Synthesis across sources, structured reasoning |
| Comparative | 10 | 1 easy, 5 medium, 4 hard | Multi-entity retrieval, balanced coverage |
| Ambiguous | 5 | 5 easy | Clarification quality, suggestion relevance |

Metrics computed: classification accuracy, ticker recall, hallucination score, confidence distribution, latency/cost per query type.

```bash
python run_eval.py          # Full eval
python run_eval.py --max 5  # Quick test
```

Results saved to `data/eval/eval_results.csv` and `data/eval/eval_summary.json`.

## Project Structure

```
├── src/
│   ├── pipeline.py                  # End-to-end RAG orchestrator
│   ├── feedback.py                  # Interaction + feedback JSONL logging
│   ├── ingestion/
│   │   ├── downloader.py            # SEC EDGAR filing downloader
│   │   └── parser.py                # 10-K parser, chunker, metadata enrichment
│   ├── retrieval/
│   │   ├── query_classifier.py      # 2-stage classifier (regex + zero-shot)
│   │   ├── vector_store.py          # ChromaDB + BM25 + hybrid RRF search
│   │   ├── reranker.py              # Cross-encoder reranking
│   │   └── pipeline.py              # 4 query-type retrieval strategies
│   ├── generation/
│   │   ├── generator.py             # Per-type prompts, Groq/Gemini LLM, citations
│   │   └── hallucination.py         # NLI entailment checker (DeBERTa)
│   └── evaluation/
│       ├── eval_dataset.py          # 50-question eval set with ground truth
│       └── evaluator.py             # Metrics computation + reporting
├── tests/
│   └── test_rag.py                  # 37 tests (classifier, parser, prompts, etc.)
├── dashboards/
│   └── app.py                       # Streamlit UI (search + admin metrics)
├── config/
│   └── settings.yaml                # All parameters with documented reasoning
├── run_ingest.py                    # Download + parse + index
├── run_eval.py                      # Run evaluation suite
└── data/
    ├── filings/                     # Downloaded SEC filings (gitignored)
    ├── chunks.jsonl                 # Parsed chunks (gitignored)
    ├── chroma_db/                   # Vector store (gitignored)
    ├── bm25_index.pkl               # Keyword index (gitignored)
    └── eval/                        # Evaluation results (gitignored)
```

## Tech Stack & Design Decisions

| Component | Choice | Why |
|---|---|---|
| Embeddings | BGE-base-en-v1.5 | 3-5% better than MiniLM on MTEB retrieval benchmarks. BGE-large is only 2% better but 3x slower/larger. OpenAI ada-002 costs money with similar quality. |
| Vector Store | ChromaDB | Zero-config, embedded, supports native `where` clause metadata filtering during search (since v0.4+). Deploys on Streamlit Cloud without a separate server. In production, Qdrant or Weaviate for concurrent writes and horizontal scaling. |
| Keyword Search | BM25 (rank_bm25) | Catches exact-match queries that semantic embeddings miss. "$394.3 billion" matches BM25 directly but won't match cosine similarity on "Apple revenue". |
| Hybrid Fusion | Reciprocal Rank Fusion | Better than score averaging because semantic and BM25 scores are on incompatible scales (cosine similarity vs BM25 TF-IDF). RRF only uses rank positions: `score(d) = Σ 1/(k + rank_i(d))`. |
| Reranker | ms-marco-MiniLM-L-12-v2 | Cross-encoder jointly attends to query+document (unlike bi-encoders which encode separately), giving 15-20% better ranking. This is how production search engines work: fast retrieval → precise reranking. |
| LLM | Groq (Llama 3.1 8B, free tier) | Free, fast inference (~200ms TTFT). Supports Gemini/GPT-4/Claude as drop-in alternatives — the generator abstracts the provider. Groq chosen over Gemini due to more generous rate limits (14,400 req/day vs Gemini's 1,500). |
| Hallucination | nli-deberta-v3-base | 3% better than RoBERTa-large-MNLI on NLI benchmarks. Better at long-premise entailment (our chunks are 512 tokens). |
| Classification | Rule-based + BART-MNLI zero-shot | Rules handle ~70% of queries with zero latency and zero cost. Zero-shot catches edge cases without fine-tuning data. |
| Chunking | 512 tokens, 64 overlap (tiktoken) | Token-based, not character-based, for accurate LLM context control. 512 is the sweet spot: 256 splits mid-sentence in tables, 1024 dilutes retrieval with irrelevant content. |
| Data | SEC 10-K filings (EDGAR) | Complex financial prose with tables, legal language, cross-references. Signals domain awareness. Publicly available. |

## Dashboard

Two pages:

1. **Search** — Query input with example queries, auto-classification badge, answer with confidence-colored border, expandable citations with source text, hallucination warnings, thumbs up/down feedback
2. **Admin Metrics** — KPIs (total queries, avg latency, avg hallucination score), query type distribution pie chart, confidence distribution, per-type latency/hallucination breakdown, raw interaction logs

## Testing

37 tests across 8 test classes:

| Class | Tests | What It Covers |
|---|---|---|
| `TestQueryClassifierRuleBased` | 12 | Factoid/analytical/comparative/ambiguous pattern matching |
| `TestQueryDecomposition` | 2 | Comparative query → sub-query decomposition |
| `TestParser` | 8 | Chunking, section detection, fiscal year extraction, HTML parsing |
| `TestPromptFormatting` | 3 | Source formatting, template existence, placeholder validation |
| `TestSentenceSplitting` | 4 | Sentence splitting for hallucination detection |
| `TestFeedbackLogger` | 2 | JSONL logging round-trip |
| `TestEvalDataset` | 5 | Dataset integrity (50 queries, type distribution, required fields) |
| `TestHybridSearchLogic` | 1 | Reciprocal Rank Fusion merge correctness |

All tests are offline — no model loading, no API calls.

## License

MIT
