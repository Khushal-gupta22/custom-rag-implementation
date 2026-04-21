"""
Document Parser & Chunker
==========================
Parses SEC 10-K filings (HTML/text), extracts sections,
and chunks into 512-token segments with metadata enrichment.

Key design decisions:
- Token-based chunking (not character-based) for accurate LLM context control
- 64-token overlap to prevent splitting key facts at boundaries
- Metadata per chunk: ticker, company, fiscal year, section name, source file
  This enables filtered retrieval ("only Apple's risk factors from 2023")
"""

import os
import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import tiktoken
from bs4 import BeautifulSoup
from loguru import logger


@dataclass
class Chunk:
    """A single chunk of document text with metadata."""
    chunk_id: str
    text: str
    ticker: str
    company_name: str
    fiscal_year: str
    section: str
    filing_type: str
    source_file: str
    chunk_index: int
    token_count: int
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return asdict(self)


# ── SEC 10-K Section Patterns ──
# 10-K filings have a standard structure. We extract section names
# to attach as metadata. This enables filtered retrieval.
SEC_SECTIONS = {
    r"(?:item\s*1[.\s]*(?:business|description))": "Business",
    r"(?:item\s*1a[.\s]*risk\s*factors?)": "Risk Factors",
    r"(?:item\s*1b[.\s]*unresolved\s*staff)": "Unresolved Staff Comments",
    r"(?:item\s*2[.\s]*properties)": "Properties",
    r"(?:item\s*3[.\s]*legal)": "Legal Proceedings",
    r"(?:item\s*5[.\s]*market)": "Market Information",
    r"(?:item\s*6[.\s]*(?:selected|reserved))": "Selected Financial Data",
    r"(?:item\s*7[.\s]*management)": "MD&A",
    r"(?:item\s*7a[.\s]*quant)": "Market Risk Disclosures",
    r"(?:item\s*8[.\s]*financial\s*statements)": "Financial Statements",
    r"(?:item\s*9[.\s]*changes)": "Accounting Disagreements",
    r"(?:item\s*10[.\s]*directors)": "Directors & Officers",
    r"(?:item\s*11[.\s]*executive\s*comp)": "Executive Compensation",
    r"(?:item\s*12[.\s]*security)": "Security Ownership",
    r"(?:item\s*13[.\s]*certain\s*rel)": "Related Party Transactions",
    r"(?:item\s*14[.\s]*principal)": "Accountant Fees",
    r"(?:item\s*15[.\s]*exhibits)": "Exhibits",
}


def parse_html_filing(filepath: str) -> str:
    """
    Parse an SEC HTML filing into clean text.
    
    SEC filings are notoriously messy HTML — nested tables, inline CSS,
    non-breaking spaces, repeated headers. This extracts readable text
    while preserving table structure where possible.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        raw_html = f.read()
    
    soup = BeautifulSoup(raw_html, "html.parser")
    
    # Remove scripts, styles, and hidden elements
    for tag in soup.find_all(["script", "style", "meta", "link"]):
        tag.decompose()
    
    # Extract text
    text = soup.get_text(separator="\n")
    
    # Clean up
    # Replace multiple whitespace/newlines with single
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    # Remove non-breaking spaces
    text = text.replace('\xa0', ' ')
    # Remove excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def parse_text_filing(filepath: str) -> str:
    """
    Parse a plain text SEC filing.
    
    SEC full-submission.txt files contain SGML headers, XBRL data,
    base64 images, and other non-content. We extract just the main
    10-K document by finding the HTML content between <DOCUMENT> tags
    with TYPE 10-K, or fall back to extracting the largest HTML block.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    
    # Try to extract the main 10-K document from full-submission format
    text = _extract_10k_from_submission(raw)
    
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = text.replace('\xa0', ' ')
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def _extract_10k_from_submission(raw: str) -> str:
    """
    Extract the main 10-K HTML document from a full-submission.txt.
    
    Full-submissions contain multiple <DOCUMENT> blocks. We want the one
    with TYPE=10-K (the actual annual report), not XBRL, graphics, etc.
    """
    # Find all DOCUMENT blocks
    doc_pattern = re.compile(
        r'<DOCUMENT>\s*<TYPE>([^\n<]+).*?<TEXT>(.*?)</TEXT>',
        re.DOTALL | re.IGNORECASE
    )
    
    best_text = ""
    best_type = ""
    
    for match in doc_pattern.finditer(raw):
        doc_type = match.group(1).strip()
        doc_content = match.group(2)
        
        # Prefer the 10-K document type
        if doc_type.upper() in ('10-K', '10-K/A'):
            # Parse as HTML to extract text
            soup = BeautifulSoup(doc_content, "html.parser")
            for tag in soup.find_all(["script", "style", "meta", "link",
                                       "ix:header", "ix:hidden"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            
            # Only use if it's substantial
            if len(text) > len(best_text):
                best_text = text
                best_type = doc_type
    
    if best_text and len(best_text) > 5000:
        logger.info(f"  Extracted {best_type} document ({len(best_text)} chars)")
        return best_text
    
    # Fallback: extract ALL text but skip XBRL and base64
    logger.info("  Fallback: extracting text from full submission")
    # Remove XBRL tags and content
    cleaned = re.sub(r'<ix:.*?>.*?</ix:.*?>', '', raw, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<xbrl>.*?</xbrl>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # Remove base64 encoded content (images, PDFs)
    cleaned = re.sub(r'<TEXT>\s*begin \d+ .*?end\s*</TEXT>', '', cleaned, flags=re.DOTALL)
    # Remove SGML headers
    cleaned = re.sub(r'^<SEC-HEADER>.*?</SEC-HEADER>', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'^<ACCEPTANCE-DATETIME>.*?\n', '', cleaned, flags=re.MULTILINE)
    
    soup = BeautifulSoup(cleaned, "html.parser")
    for tag in soup.find_all(["script", "style", "meta", "link"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    
    return text
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def detect_section(text_window: str) -> str:
    """
    Detect which SEC section a chunk of text belongs to.
    Uses regex matching on the first 200 chars of surrounding context.
    """
    lower = text_window[:500].lower()
    for pattern, section_name in SEC_SECTIONS.items():
        if re.search(pattern, lower):
            return section_name
    return "General"


def extract_fiscal_year(text: str, filepath: str) -> str:
    """
    Extract fiscal year from filing text or filename.
    Looks for patterns like "fiscal year ended September 30, 2023"
    or "for the year ended December 31, 2022".
    Also checks SEC SGML headers for CONFORMED PERIOD OF REPORT.
    """
    # Check SGML header first (most reliable)
    period_match = re.search(r'CONFORMED PERIOD OF REPORT:\s*(\d{4})', text[:3000])
    if period_match:
        return period_match.group(1)
    
    # Check filing date from header
    filed_match = re.search(r'FILED AS OF DATE:\s*(\d{4})', text[:3000])
    
    patterns = [
        r"(?:fiscal\s+year|year)\s+ended?\s+\w+\s+\d{1,2},?\s+(\d{4})",
        r"for\s+the\s+(?:fiscal\s+)?year\s+ended?\s+\w+\s+\d{1,2},?\s+(\d{4})",
        r"(\d{4})\s+(?:annual\s+report|10-K)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text[:10000], re.IGNORECASE)
        if match:
            year = match.group(1)
            if 2018 <= int(year) <= 2026:
                return year
    
    if filed_match:
        return filed_match.group(1)
    
    # Fallback: extract year from filepath
    year_match = re.search(r'20[12]\d', filepath)
    if year_match:
        return year_match.group(0)
    
    return "Unknown"


def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 64,
               tokenizer_name: str = "cl100k_base") -> list[dict]:
    """
    Split text into token-based chunks with overlap.
    
    Uses tiktoken for accurate token counting (same tokenizer as GPT-4).
    Character-based splitting is unreliable because token != character
    (e.g., "$394.3 billion" is 4 tokens but 15 characters).
    
    Returns list of dicts with 'text', 'token_count', 'start_idx'.
    """
    encoder = tiktoken.get_encoding(tokenizer_name)
    tokens = encoder.encode(text)
    
    chunks = []
    start = 0
    
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = encoder.decode(chunk_tokens)
        
        chunks.append({
            "text": chunk_text.strip(),
            "token_count": len(chunk_tokens),
            "start_idx": start,
        })
        
        # Advance by (chunk_size - overlap)
        start += chunk_size - chunk_overlap
        
        # Avoid tiny trailing chunks
        if len(tokens) - start < chunk_overlap:
            break
    
    return chunks


def process_filing(filepath: str, ticker: str, company_name: str,
                   filing_type: str = "10-K",
                   chunk_size: int = 512, chunk_overlap: int = 64) -> list[Chunk]:
    """
    Full pipeline: parse → extract metadata → chunk → enrich.
    
    Returns list of Chunk objects ready for embedding.
    """
    logger.info(f"Processing {ticker} filing: {Path(filepath).name}")
    
    # Parse based on file type
    ext = Path(filepath).suffix.lower()
    if ext in ('.htm', '.html'):
        text = parse_html_filing(filepath)
    else:
        text = parse_text_filing(filepath)
    
    if len(text) < 100:
        logger.warning(f"Filing too short ({len(text)} chars), skipping: {filepath}")
        return []
    
    # Extract fiscal year
    fiscal_year = extract_fiscal_year(text, filepath)
    logger.info(f"  Fiscal year: {fiscal_year}")
    
    # Chunk
    raw_chunks = chunk_text(text, chunk_size, chunk_overlap)
    logger.info(f"  Generated {len(raw_chunks)} chunks")
    
    # Enrich each chunk with metadata
    chunks = []
    current_section = "General"
    
    for i, raw in enumerate(raw_chunks):
        # Detect section from chunk text
        detected = detect_section(raw["text"])
        if detected != "General":
            current_section = detected
        
        # Generate deterministic chunk ID
        chunk_id = hashlib.md5(
            f"{ticker}:{fiscal_year}:{i}:{raw['text'][:50]}".encode()
        ).hexdigest()[:12]
        
        chunk = Chunk(
            chunk_id=chunk_id,
            text=raw["text"],
            ticker=ticker,
            company_name=company_name,
            fiscal_year=fiscal_year,
            section=current_section,
            filing_type=filing_type,
            source_file=Path(filepath).name,
            chunk_index=i,
            token_count=raw["token_count"],
            metadata={
                "ticker": ticker,
                "company_name": company_name,
                "fiscal_year": fiscal_year,
                "section": current_section,
                "filing_type": filing_type,
            }
        )
        chunks.append(chunk)
    
    logger.info(f"  Sections found: {set(c.section for c in chunks)}")
    return chunks


def process_all_filings(filings_dir: str = "data/filings",
                        config_path: str = "config/settings.yaml") -> list[Chunk]:
    """
    Process all downloaded filings in the directory.
    
    Returns all chunks across all filings.
    """
    import yaml
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    chunk_size = config["chunking"]["chunk_size"]
    chunk_overlap = config["chunking"]["chunk_overlap"]
    companies = {c["ticker"]: c["name"] for c in config["edgar"]["companies"]}
    
    all_chunks = []
    filings_path = Path(filings_dir) / "sec-edgar-filings"
    
    if not filings_path.exists():
        logger.warning(f"No filings found at {filings_path}")
        return all_chunks
    
    for ticker_dir in sorted(filings_path.iterdir()):
        if not ticker_dir.is_dir():
            continue
        ticker = ticker_dir.name
        company_name = companies.get(ticker, ticker)
        
        for filing_type_dir in ticker_dir.iterdir():
            if not filing_type_dir.is_dir():
                continue
            filing_type = filing_type_dir.name
            
            for filing_dir in sorted(filing_type_dir.iterdir()):
                if not filing_dir.is_dir():
                    continue
                
                # Find main document
                for f in filing_dir.iterdir():
                    if f.suffix in ('.htm', '.html', '.txt') and f.stat().st_size > 1000:
                        chunks = process_filing(
                            str(f), ticker, company_name, filing_type,
                            chunk_size, chunk_overlap
                        )
                        all_chunks.extend(chunks)
                        break  # one main doc per filing dir
    
    logger.info(f"Total chunks across all filings: {len(all_chunks)}")
    return all_chunks


def save_chunks(chunks: list[Chunk], output_path: str = "data/chunks.jsonl"):
    """Save chunks to JSONL for inspection and reloading."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks(input_path: str = "data/chunks.jsonl") -> list[Chunk]:
    """Load chunks from JSONL."""
    chunks = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            chunks.append(Chunk(**data))
    logger.info(f"Loaded {len(chunks)} chunks from {input_path}")
    return chunks
