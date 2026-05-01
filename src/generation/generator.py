"""
Grounded Generation with Per-Type Prompts
===========================================
Generates answers using an LLM with query-type-specific prompt templates.

Each query type gets a different prompt that enforces:
- FACTOID:     Extract exact figures, cite sources, say "not found" if missing
- ANALYTICAL:  Structured sections, note limitations, synthesize across sources
- COMPARATIVE: Table format, side-by-side data, balanced coverage
- AMBIGUOUS:   Suggest specific follow-up questions based on available data

Citations use [1], [2], etc. format mapped to source chunks.

Supports Groq (free tier, Llama 3.1) and Google Gemini as LLM backends.
"""

import os
import json
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


@dataclass
class GenerationResult:
    """Result of answer generation."""
    answer: str
    query_type: str
    citations: list[dict]  # [{index, chunk_id, text_snippet, source}]
    model: str
    temperature: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_estimate: float = 0.0  # USD
    
    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "query_type": self.query_type,
            "citations": self.citations,
            "model": self.model,
            "temperature": self.temperature,
            "cost_estimate": self.cost_estimate,
        }


# ── Prompt Templates ──
# Each template enforces different answer structure and behavior.

FACTOID_PROMPT = """You are a financial analyst assistant. Answer the question using ONLY the provided source documents.

RULES:
- Extract the exact figure, date, or fact from the sources
- Cite every claim using [1], [2], etc. corresponding to the source numbers
- If the answer is not in the sources, say "I don't have enough information in the provided documents to answer this question."
- Do NOT infer, estimate, or calculate values not explicitly stated
- Be concise — one paragraph maximum

SOURCES:
{sources}

QUESTION: {query}

ANSWER:"""

ANALYTICAL_PROMPT = """You are a financial analyst assistant. Provide a thorough analysis using ONLY the provided source documents.

RULES:
- Structure your answer with clear sections if the topic has multiple aspects
- Cite every claim using [1], [2], etc. corresponding to the source numbers
- Note any limitations or gaps in the available information
- Synthesize information across multiple sources when relevant
- If the sources don't contain enough information, explicitly state what's missing
- Aim for 2-4 paragraphs

SOURCES:
{sources}

QUESTION: {query}

ANALYSIS:"""

COMPARATIVE_PROMPT = """You are a financial analyst assistant. Compare the entities mentioned using ONLY the provided source documents.

RULES:
- Present the comparison in a structured format (use a table if possible)
- Cover the same dimensions for each entity for fair comparison
- Cite every data point using [1], [2], etc. corresponding to the source numbers
- If data is available for one entity but not the other, explicitly note the gap
- End with a brief summary of key differences
- Do NOT make subjective judgments about which is "better"

SOURCES:
{sources}

QUESTION: {query}

COMPARISON:"""

AMBIGUOUS_PROMPT = """You are a financial analyst assistant. The user's question is too vague to answer directly. Based on the available source documents, suggest specific questions they could ask instead.

RULES:
- Suggest 3-5 specific, answerable questions based on what's in the sources
- Each suggestion should be a complete, well-formed question
- Group suggestions by topic if possible
- Briefly explain why each suggestion would be useful
- Do NOT attempt to answer the original vague question

AVAILABLE CONTEXT (for generating suggestions):
{sources}

VAGUE QUESTION: {query}

SUGGESTED QUESTIONS:"""

PROMPT_MAP = {
    "factoid": FACTOID_PROMPT,
    "analytical": ANALYTICAL_PROMPT,
    "comparative": COMPARATIVE_PROMPT,
    "ambiguous": AMBIGUOUS_PROMPT,
}


def format_sources(chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Format retrieved chunks as numbered sources for the prompt.
    Also returns citation metadata for the response.
    """
    sources_text = ""
    citations = []
    
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        ticker = meta.get("ticker", "Unknown")
        year = meta.get("fiscal_year", "Unknown")
        section = meta.get("section", "General")
        
        source_header = f"[{i}] {ticker} {year} — {section}"
        sources_text += f"{source_header}\n{chunk['text']}\n\n"
        
        citations.append({
            "index": i,
            "chunk_id": chunk.get("chunk_id", ""),
            "text_snippet": chunk["text"][:200] + "...",
            "ticker": ticker,
            "fiscal_year": year,
            "section": section,
            "score": chunk.get("score", 0),
        })
    
    return sources_text, citations


class AnswerGenerator:
    """
    Generates grounded answers using query-type-specific prompts.
    
    Supports multiple LLM backends:
    - Groq (free tier, Llama 3.1 8B)
    - Google Gemini (free tier)
    - OpenAI (GPT-4o / GPT-4o-mini — best quality, paid)
    """
    
    def __init__(self, config: dict):
        self.config = config
        gen_config = config.get("generation", {})
        self.provider = gen_config.get("provider", "groq")
        self.model = gen_config.get("model", "llama-3.1-8b-instant")
        self.temperatures = gen_config.get("temperature", {})
        self.max_tokens = gen_config.get("max_tokens", 1024)
        self._client = None
    
    @property
    def client(self):
        """Lazy-load LLM client."""
        if self._client is None:
            if self.provider == "groq":
                self._client = self._init_groq()
            elif self.provider == "gemini":
                self._client = self._init_gemini()
            elif self.provider == "openai":
                self._client = self._init_openai()
            elif self.provider == "anthropic":
                self._client = self._init_anthropic()
            else:
                raise ValueError(f"Unknown LLM provider: {self.provider}")
        return self._client
    
    def _init_groq(self):
        """Initialize Groq client."""
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com"
            )
        logger.info(f"Initializing Groq client (model: {self.model})")
        return Groq(api_key=api_key)
    
    def _init_openai(self):
        """Initialize OpenAI client."""
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not set. Get a key at https://platform.openai.com/api-keys"
            )
        logger.info(f"Initializing OpenAI client (model: {self.model})")
        return OpenAI(api_key=api_key)
    
    def _init_anthropic(self):
        """Initialize Anthropic Claude client."""
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Get a key at https://console.anthropic.com/settings/keys"
            )
        logger.info(f"Initializing Anthropic client (model: {self.model})")
        return anthropic.Anthropic(api_key=api_key)
    
    def _init_gemini(self):
        """Initialize Google Gemini client using the new google-genai SDK."""
        from google import genai
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not set. Get a free key at https://aistudio.google.com/apikey"
            )
        logger.info(f"Initializing Gemini client (model: {self.model})")
        return genai.Client(api_key=api_key)
    
    def generate(self, query: str, query_type: str,
                 retrieved_chunks: list[dict]) -> GenerationResult:
        """
        Generate a grounded answer using the appropriate prompt template.
        
        Args:
            query: the user's question
            query_type: one of "factoid", "analytical", "comparative", "ambiguous"
            retrieved_chunks: list of retrieved chunks with 'text' and 'metadata'
        
        Returns:
            GenerationResult with answer, citations, and metadata
        """
        # Format sources
        sources_text, citations = format_sources(retrieved_chunks)
        
        # Select prompt template
        prompt_template = PROMPT_MAP.get(query_type, FACTOID_PROMPT)
        prompt = prompt_template.format(sources=sources_text, query=query)
        
        # Select temperature
        temperature = self.temperatures.get(query_type, 0.1)
        
        logger.info(f"Generating {query_type} answer (temp={temperature}, "
                    f"sources={len(retrieved_chunks)})")
        
        # Call LLM
        if self.provider == "groq":
            answer, usage = self._call_groq(prompt, temperature)
        elif self.provider == "openai":
            answer, usage = self._call_openai(prompt, temperature)
        elif self.provider == "anthropic":
            answer, usage = self._call_anthropic(prompt, temperature)
        elif self.provider == "gemini":
            answer, usage = self._call_gemini(prompt, temperature)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
        
        # Estimate cost (Groq free tier = $0, but track for awareness)
        cost = self._estimate_cost(usage)
        
        return GenerationResult(
            answer=answer,
            query_type=query_type,
            citations=citations,
            model=self.model,
            temperature=temperature,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            cost_estimate=cost,
        )
    
    def _call_groq(self, prompt: str, temperature: float) -> tuple[str, dict]:
        """Call Groq API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=self.max_tokens,
        )
        
        answer = response.choices[0].message.content
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
        
        return answer, usage
    
    def _call_openai(self, prompt: str, temperature: float) -> tuple[str, dict]:
        """Call OpenAI API (GPT-4o, GPT-4o-mini, etc.)."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=self.max_tokens,
        )
        
        answer = response.choices[0].message.content
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
        
        return answer, usage
    
    def _call_anthropic(self, prompt: str, temperature: float) -> tuple[str, dict]:
        """Call Anthropic Claude API."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        
        answer = response.content[0].text
        usage = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
        }
        
        return answer, usage
    
    def _call_gemini(self, prompt: str, temperature: float) -> tuple[str, dict]:
        """Call Google Gemini API using the new google-genai SDK."""
        from google.genai import types
        
        # Disable SDK's aggressive auto-retry on 429 — it burns quota
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=self.max_tokens,
                    http_options=types.HttpOptions(
                        api_version="v1beta",
                        timeout=60_000,
                    ),
                )
            )
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                raise RuntimeError(
                    "Gemini API rate limit exceeded. Your free tier daily quota "
                    "is exhausted. Wait until midnight PT for reset, or switch "
                    "model in config/settings.yaml (try gemini-2.0-flash-lite)."
                ) from e
            raise
        
        answer = response.text
        # Extract token counts if available
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            um = response.usage_metadata
            usage["prompt_tokens"] = getattr(um, 'prompt_token_count', 0) or 0
            usage["completion_tokens"] = getattr(um, 'candidates_token_count', 0) or 0
        
        return answer, usage
    
    def _estimate_cost(self, usage: dict) -> float:
        """
        Estimate cost per query.
        
        Gemini free tier: $0 (rate-limited)
        Groq free tier: $0 (rate-limited)
        For reference, GPT-4 pricing for comparison:
        - Input: $0.03 / 1K tokens
        - Output: $0.06 / 1K tokens
        """
        if self.provider in ("groq", "gemini"):
            return 0.0  # free tier
        
        # OpenAI pricing (GPT-4o as of 2024)
        if self.provider == "openai":
            if "gpt-4o-mini" in self.model:
                prompt_cost = usage.get("prompt_tokens", 0) / 1_000_000 * 0.15
                completion_cost = usage.get("completion_tokens", 0) / 1_000_000 * 0.60
            else:  # gpt-4o
                prompt_cost = usage.get("prompt_tokens", 0) / 1_000_000 * 2.50
                completion_cost = usage.get("completion_tokens", 0) / 1_000_000 * 10.00
            return prompt_cost + completion_cost
        
        # Anthropic pricing (Claude 3.5/4)
        if self.provider == "anthropic":
            if "haiku" in self.model:
                prompt_cost = usage.get("prompt_tokens", 0) / 1_000_000 * 0.25
                completion_cost = usage.get("completion_tokens", 0) / 1_000_000 * 1.25
            elif "sonnet" in self.model:
                prompt_cost = usage.get("prompt_tokens", 0) / 1_000_000 * 3.00
                completion_cost = usage.get("completion_tokens", 0) / 1_000_000 * 15.00
            else:  # opus
                prompt_cost = usage.get("prompt_tokens", 0) / 1_000_000 * 15.00
                completion_cost = usage.get("completion_tokens", 0) / 1_000_000 * 75.00
            return prompt_cost + completion_cost
        
        # GPT-4 equivalent cost for comparison
        prompt_cost = usage.get("prompt_tokens", 0) / 1000 * 0.03
        completion_cost = usage.get("completion_tokens", 0) / 1000 * 0.06
        return prompt_cost + completion_cost
