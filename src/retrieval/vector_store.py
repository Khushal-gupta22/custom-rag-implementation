"""
Embedding & Vector Store
=========================
Embeds document chunks using BGE-base-en-v1.5 and stores them in ChromaDB
with full metadata for filtered retrieval.

Also builds a BM25 index for hybrid search (semantic + keyword).

Design decisions:
- BGE over MiniLM: 3-5% better on MTEB retrieval benchmarks
- ChromaDB over Qdrant: zero-config, embedded, supports metadata filtering,
  deploys on Streamlit Cloud without a separate server
- BM25 alongside semantic: catches exact-match queries that semantic
  embeddings miss ("$394.3 billion" won't match semantic "Apple revenue"
  as well as BM25 will)
"""

import os
import pickle
from typing import Optional

import numpy as np
from loguru import logger

from src.ingestion.parser import Chunk


class VectorStore:
    """
    Manages ChromaDB vector store with BGE embeddings
    and a parallel BM25 index for hybrid retrieval.
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.embed_config = config["embedding"]
        self.vs_config = config["vector_store"]
        self.bm25_config = config["bm25"]
        
        self._embedding_model = None
        self._chroma_client = None
        self._collection = None
        self._bm25 = None
        self._chunk_lookup = {}  # chunk_id -> Chunk for BM25 results
    
    @property
    def embedding_model(self):
        """Lazy-load embedding model (heavy, ~500MB)."""
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            model_name = self.embed_config["model_name"]
            logger.info(f"Loading embedding model: {model_name}")
            self._embedding_model = SentenceTransformer(model_name)
            logger.info("Embedding model loaded")
        return self._embedding_model
    
    @property
    def collection(self):
        """Lazy-load ChromaDB collection."""
        if self._collection is None:
            import chromadb
            persist_dir = self.vs_config["persist_directory"]
            os.makedirs(persist_dir, exist_ok=True)
            
            self._chroma_client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.vs_config["collection_name"],
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"ChromaDB collection '{self.vs_config['collection_name']}' "
                        f"loaded ({self._collection.count()} documents)")
        return self._collection
    
    def embed_texts(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        """
        Embed a list of texts using BGE model.
        
        BGE models require a specific prefix for queries (but not documents)
        for optimal retrieval performance.
        """
        if is_query:
            prefix = self.embed_config.get("query_prefix", "")
            texts = [prefix + t for t in texts]
        
        batch_size = self.embed_config.get("batch_size", 64)
        embeddings = self.embedding_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True  # cosine similarity = dot product
        )
        return embeddings.tolist()
    
    def index_chunks(self, chunks: list[Chunk], force_reindex: bool = False):
        """
        Index all chunks into ChromaDB and build BM25 index.
        
        Skips chunks that are already indexed (by chunk_id) unless
        force_reindex is True.
        """
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        # Check existing
        existing_ids = set()
        if not force_reindex and self.collection.count() > 0:
            existing = self.collection.get()
            existing_ids = set(existing["ids"])
            logger.info(f"Found {len(existing_ids)} existing chunks in store")
        
        # Filter new chunks
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        
        if not new_chunks and not force_reindex:
            logger.info("All chunks already indexed, skipping")
            self._build_bm25(chunks)
            return
        
        if force_reindex:
            # Clear and reindex everything
            logger.info("Force reindexing: clearing existing data")
            import chromadb
            persist_dir = self.vs_config["persist_directory"]
            self._chroma_client = chromadb.PersistentClient(path=persist_dir)
            try:
                self._chroma_client.delete_collection(self.vs_config["collection_name"])
            except Exception:
                pass
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.vs_config["collection_name"],
                metadata={"hnsw:space": "cosine"}
            )
            new_chunks = chunks
        
        logger.info(f"Indexing {len(new_chunks)} chunks...")
        
        # Embed in batches
        texts = [c.text for c in new_chunks]
        embeddings = self.embed_texts(texts, is_query=False)
        
        # Prepare ChromaDB format
        ids = [c.chunk_id for c in new_chunks]
        metadatas = [c.metadata for c in new_chunks]
        documents = texts
        
        # ChromaDB has a batch limit of ~5461 items
        batch_size = 5000
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            self.collection.add(
                ids=ids[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
                documents=documents[i:end]
            )
            logger.info(f"  Indexed batch {i//batch_size + 1}: {end - i} chunks")
        
        logger.info(f"Total indexed: {self.collection.count()} chunks")
        
        # Build BM25 index
        self._build_bm25(chunks)
    
    def _build_bm25(self, chunks: list[Chunk]):
        """Build BM25 index for keyword search."""
        from rank_bm25 import BM25Okapi
        
        logger.info("Building BM25 index...")
        
        # Tokenize for BM25 (simple whitespace + lowercase)
        tokenized = [c.text.lower().split() for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        
        # Store chunk lookup
        self._chunk_lookup = {c.chunk_id: c for c in chunks}
        self._bm25_chunks = chunks  # ordered list for BM25 scoring
        
        # Persist BM25 index
        bm25_path = self.bm25_config["index_path"]
        os.makedirs(os.path.dirname(bm25_path), exist_ok=True)
        with open(bm25_path, "wb") as f:
            pickle.dump({
                "bm25": self._bm25,
                "chunks": chunks,
            }, f)
        
        logger.info(f"BM25 index built with {len(chunks)} documents")
    
    def load_bm25(self):
        """Load persisted BM25 index."""
        bm25_path = self.bm25_config["index_path"]
        if os.path.exists(bm25_path):
            with open(bm25_path, "rb") as f:
                data = pickle.load(f)
            self._bm25 = data["bm25"]
            self._bm25_chunks = data["chunks"]
            self._chunk_lookup = {c.chunk_id: c for c in data["chunks"]}
            logger.info(f"BM25 index loaded ({len(self._bm25_chunks)} documents)")
        else:
            logger.warning(f"BM25 index not found at {bm25_path}")
    
    def semantic_search(self, query: str, top_k: int = 10,
                        filters: Optional[dict] = None) -> list[dict]:
        """
        Semantic search using bi-encoder embeddings.
        
        Args:
            query: search query
            top_k: number of results
            filters: ChromaDB metadata filters, e.g.
                     {"ticker": "AAPL", "fiscal_year": "2023"}
        
        Returns list of dicts with 'chunk_id', 'text', 'score', 'metadata'.
        """
        query_embedding = self.embed_texts([query], is_query=True)[0]
        
        where_filter = None
        if filters:
            # Build ChromaDB where clause
            conditions = []
            for key, value in filters.items():
                if isinstance(value, list):
                    conditions.append({key: {"$in": value}})
                else:
                    conditions.append({key: value})
            
            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Convert to consistent format
        output = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                # ChromaDB returns distances (lower = closer for cosine)
                # Convert to similarity score
                distance = results["distances"][0][i]
                score = 1.0 - distance  # cosine distance to similarity
                
                output.append({
                    "chunk_id": chunk_id,
                    "text": results["documents"][0][i],
                    "score": score,
                    "metadata": results["metadatas"][0][i],
                    "source": "semantic",
                })
        
        return output
    
    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        BM25 keyword search.
        
        BM25 excels at exact-match queries with specific terms,
        numbers, or acronyms that semantic embeddings might miss.
        """
        if self._bm25 is None:
            self.load_bm25()
        
        if self._bm25 is None:
            logger.warning("BM25 index not available")
            return []
        
        query_tokens = query.lower().split()
        scores = self._bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        output = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk = self._bm25_chunks[idx]
                output.append({
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "score": float(scores[idx]),
                    "metadata": chunk.metadata,
                    "source": "bm25",
                })
        
        return output
    
    def hybrid_search(self, query: str, top_k: int = 10,
                      filters: Optional[dict] = None,
                      semantic_weight: Optional[float] = None,
                      bm25_weight: Optional[float] = None) -> list[dict]:
        """
        Hybrid search combining semantic + BM25 via Reciprocal Rank Fusion.
        
        RRF is better than simple score averaging because semantic and BM25
        scores are on different scales. RRF only uses rank positions:
        
            RRF(d) = sum(1 / (k + rank_i(d)))
        
        where k=60 (standard constant) and rank_i is the rank from each method.
        """
        retrieval_config = self.config.get("retrieval", {})
        sem_w = semantic_weight or retrieval_config.get("semantic_weight", 0.7)
        bm25_w = bm25_weight or retrieval_config.get("bm25_weight", 0.3)
        
        # Get results from both methods
        # Retrieve more than top_k from each to ensure good fusion
        sem_results = self.semantic_search(query, top_k=top_k * 2, filters=filters)
        bm25_results = self.bm25_search(query, top_k=top_k * 2)
        
        # Reciprocal Rank Fusion
        k = 60  # standard RRF constant
        rrf_scores = {}
        chunk_data = {}
        
        for rank, result in enumerate(sem_results):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + sem_w / (k + rank + 1)
            chunk_data[cid] = result
        
        for rank, result in enumerate(bm25_results):
            cid = result["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + bm25_w / (k + rank + 1)
            if cid not in chunk_data:
                chunk_data[cid] = result
        
        # Sort by RRF score
        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
        
        output = []
        for cid in sorted_ids[:top_k]:
            result = chunk_data[cid].copy()
            result["score"] = rrf_scores[cid]
            result["source"] = "hybrid"
            output.append(result)
        
        return output
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Retrieve a chunk by its ID."""
        if chunk_id in self._chunk_lookup:
            return self._chunk_lookup[chunk_id]
        
        # Fallback to ChromaDB
        result = self.collection.get(ids=[chunk_id], include=["documents", "metadatas"])
        if result["ids"]:
            return Chunk(
                chunk_id=chunk_id,
                text=result["documents"][0],
                metadata=result["metadatas"][0],
                ticker=result["metadatas"][0].get("ticker", ""),
                company_name=result["metadatas"][0].get("company_name", ""),
                fiscal_year=result["metadatas"][0].get("fiscal_year", ""),
                section=result["metadatas"][0].get("section", ""),
                filing_type=result["metadatas"][0].get("filing_type", ""),
                source_file="",
                chunk_index=0,
                token_count=0,
            )
        return None
