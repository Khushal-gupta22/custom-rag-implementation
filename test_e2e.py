import sys, os
sys.path.insert(0, '.')
from dotenv import load_dotenv
load_dotenv()
from src.pipeline import RAGPipeline

pipeline = RAGPipeline('config/settings.yaml')

# Test 1: Factoid
print('='*60)
print('TEST 1: FACTOID')
print('='*60)
r = pipeline.query('What was Apple total net revenue?')
print(f'Type: {r.query_type} | Method: {r.classification_method}')
print(f'Confidence: {r.confidence} | Hallucination: {r.hallucination_score:.2f}')
print(f'Sources: {r.num_sources} | Latency: {r.total_latency_ms:.0f}ms')
print(f'Answer:\n{r.answer[:600]}')
print()
print('Citations:')
for c in r.citations:
    idx = c["index"]
    ticker = c.get("ticker", "")
    year = c.get("fiscal_year", "")
    section = c.get("section", "")
    print(f'  [{idx}] {ticker} {year} - {section}')

# Test 2: Comparative
print()
print('='*60)
print('TEST 2: COMPARATIVE')
print('='*60)
r2 = pipeline.query('Compare Apple and Microsoft revenue')
print(f'Type: {r2.query_type} | Sub-queries: {r2.sub_queries}')
print(f'Confidence: {r2.confidence} | Sources: {r2.num_sources}')
print(f'Answer:\n{r2.answer[:600]}')

# Test 3: Ambiguous
print()
print('='*60)
print('TEST 3: AMBIGUOUS')
print('='*60)
r3 = pipeline.query('Tell me about Tesla')
print(f'Type: {r3.query_type}')
print(f'Answer:\n{r3.answer[:600]}')
