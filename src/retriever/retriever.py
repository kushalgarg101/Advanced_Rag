"""
provides the implementation for semantic, lexical, 
graph-based, and web searching.

Key Engines:
1. **Dense Retriever**: Vector-based semantic search using Chroma and neural embeddings.
2. **Sparse Retriever**: Keyword-based search using BM25 or TF-IDF.
3. **Graph Retriever**: Multi-hop expansion via knowledge graph relationships.
4. **Web Retriever**: Live Internet searching via Tavily and DuckDuckGo.
5. **Hybrid Retriever**: Weighted ensemble of dense and sparse engines.
"""

from typing import List, Dict, Tuple, Optional, Any, Iterable
import json
import math
import logging

import numpy as np
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

try:
    from rank_bm25 import BM25Okapi  # optional dependency
    _HAS_BM25 = True
except Exception:
    _HAS_BM25 = False

from langchain_core.documents import Document

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None

try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None

from langchain_chroma import Chroma  # require same adapter used in indexing


from .base import BaseRetriever

from src.logger import logger


def _to_document(item: Any) -> Document:
    """
    Accept either:
      - langchain Document
      - dict with keys {'id'|'doc_id', 'text'|'page_content', 'metadata'}
    Returns a langchain Document.
    """
    if isinstance(item, Document):
        return item
    if isinstance(item, dict):
        text = item.get("text") or item.get("page_content") or item.get("content") or ""
        metadata = dict(item.get("metadata") or {})
        # prefer explicit chunk_id in metadata, else try fallback keys
        cid = metadata.get("chunk_id") or item.get("id") or item.get("doc_id")
        if cid:
            metadata["chunk_id"] = cid
        return Document(page_content=text, metadata=metadata)
    raise ValueError("Unsupported document type for conversion to Document.")


def _safe_embed(embedding_model: Any, text: str) -> List[float]:
    """
    Call embedding model, prefer embed_query then embed_documents fallback.
    Raise on failure.
    """
    if embedding_model is None:
        raise ValueError("embedding_model is required for embedding queries.")
    try:
        if hasattr(embedding_model, "embed_query"):
            emb = embedding_model.embed_query(text)
            # Some embed_query return list-like; ensure 1-D list
            if isinstance(emb, (list, tuple, np.ndarray)):
                return list(emb)
    except Exception:
        logger.debug("embed_query failed (or not present); trying embed_documents", exc_info=True)

    # fallback
    try:
        emb_list = embedding_model.embed_documents([text])
        if not emb_list:
            raise RuntimeError("embed_documents returned empty list")
        return list(emb_list[0])
    except Exception as e:
        logger.error("Embedding call failed: %s", e)
        raise


def _minmax_normalize(arr: Iterable[float]) -> np.ndarray:
    a = np.array(list(arr), dtype=float)
    if a.size == 0:
        return a
    mn, mx = a.min(), a.max()
    if math.isclose(mn, mx):
        return np.ones_like(a)
    return (a - mn) / (mx - mn)


def _distance_to_similarity(dist: float) -> float:
    """
    Convert a distance metric into a similarity in (0,1], conservative conversion.
    Default: sim = 1 / (1 + dist)
    """
    try:
        d = float(dist)
        return 1.0 / (1.0 + max(0.0, d))
    except Exception:
        return 0.0

class RetrievalConfig:
    def __init__(self, vectorstore: Optional[Any] = None, embedding_model: Optional[Any] = None,
                 collection_name: str = "rag_index"):
        """
        vectorstore: either
           - a Chroma instance, or
           - a persist_directory path (str) where Chroma was persisted during indexing
        embedding_model: the same embeddings object used in indexing (e.g., HuggingFaceEmbeddings instance)
        collection_name: the collection name used when indexing (default 'rag_index')
        """
        self.vectorstore = vectorstore
        self.embedding_model = embedding_model
        self.collection_name = collection_name

    def get_vectorstore(self):
        if isinstance(self.vectorstore, Chroma):
            return self.vectorstore
        if isinstance(self.vectorstore, str):
            if self.embedding_model is None:
                raise ValueError("embedding_model required to instantiate Chroma from path.")
            return Chroma(collection_name=self.collection_name,
                          embedding_function=self.embedding_model,
                          persist_directory=self.vectorstore)
        raise ValueError("vectorstore must be a Chroma instance or a persist directory path string.")

class SparseRetriever(BaseRetriever):
    """
    Implements lexical (keyword-based) search.
    
    Tries to use BM25 (Okapi) for state-of-the-art sparse retrieval.
    Falls back to TF-IDF with cosine similarity if BM25 is unavailable.
    """

    def __init__(self, tokenizer: Optional[Any] = None):
        """
        Initializes the retriever with an optional tokenizer.
        """
        self.tokenizer = tokenizer or (lambda s: s.split())
        self._docs: List[Document] = []
        self._doc_ids: List[str] = []
        self._bm25 = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._doc_term_matrix = None

    def build(self, docs: List[Any]):
        """
        Builds the sparse index from a set of documents.
        """
        # canonicalize to Document
        self._docs = [_to_document(d) for d in docs]
        self._doc_ids = [ (d.metadata.get("chunk_id") if d.metadata else f"doc_{i}") or f"doc_{i}" for i, d in enumerate(self._docs) ]
        texts = [d.page_content or "" for d in self._docs]

        if _HAS_BM25:
            tokenized = [self.tokenizer(t.lower()) for t in texts]
            self._bm25 = BM25Okapi(tokenized)
            logger.info("SparseRetriever: built BM25 index with %d docs", len(texts))
        elif _HAS_SKLEARN:
            self._vectorizer = TfidfVectorizer(max_features=50000)
            self._doc_term_matrix = self._vectorizer.fit_transform(texts)
            logger.info("SparseRetriever: built TF-IDF matrix with %d docs", len(texts))
        else:
            logger.warning("SparseRetriever: TF-IDF fallback unavailable (sklearn not found). Sparse retrieval disabled.")

    def retrieve(self, query: str, k: int = 10, chat_id: Optional[int] = None) -> List[Tuple[str, float, Document]]:
        """
        Performs keyword search. Supports post-retrieval filtering by chat_id.
        """
        # For sparse, we buffer K to handle post-filtering
        search_k = k * 5 if chat_id is not None else k
        
        matches = []
        if _HAS_BM25 and self._bm25 is not None:
            tokens = self.tokenizer(query.lower())
            scores = self._bm25.get_scores(tokens)
            idx = np.argsort(scores)[::-1][:search_k]
            matches = [(self._doc_ids[i], float(scores[i]), self._docs[i]) for i in idx]

        elif self._vectorizer is not None and self._doc_term_matrix is not None:
            qv = self._vectorizer.transform([query])
            sims = cosine_similarity(qv, self._doc_term_matrix).flatten()
            idx = np.argsort(sims)[::-1][:search_k]
            matches = [(self._doc_ids[i], float(sims[i]), self._docs[i]) for i in idx]

        # Filter by chat_id if requested
        if chat_id is not None:
            filtered = []
            for mid, score, doc in matches:
                doc_chat = doc.metadata.get("chat_id")
                if doc_chat is not None and int(doc_chat) == int(chat_id):
                    doc.metadata["retrieval_origin"] = "sparse"
                    filtered.append((mid, score, doc))
            return filtered[:k]

        for mid, score, doc in matches:
            doc.metadata["retrieval_origin"] = "sparse"
        return matches[:k]

class DenseRetriever(BaseRetriever):
    """
    Implements semantic (vector-based) search.
    
    Utilizes neural embeddings and ChromaDB to find contexts based on 
    conceptual similarity rather than literal keyword matches.
    """

    def __init__(self, vectorstore: Any, embedding_model: Any):
        """
        Initializes the retriever with a vectorstore and an embedding model.
        """
        self.vs = vectorstore
        self.embedding_model = embedding_model

    def retrieve(self, query: str, k: int = 10, filter: Optional[Dict] = None) -> List[Tuple[Optional[str], float, Document]]:
        """
        The standard retrieval interface.
        """
        return self.retrieve_by_text(query, k=k, filter=filter)

    def retrieve_by_text(self, q: str, k: int = 10, filter: Optional[Dict] = None) -> List[Tuple[Optional[str], float, Document]]:
        emb = _safe_embed(self.embedding_model, q)
        return self.retrieve_by_vector(emb, k=k, filter=filter)

    def retrieve_by_vector(self, emb: List[float], k: int = 10, filter: Optional[Dict] = None) -> List[Tuple[Optional[str], float, Document]]:
        """
        Query vectorstore using embedding. Handles multiple common shapes of Chroma/langchain clients.
        Returns list of tuples: (chunk_id | parent_id or None, score (similarity), Document)
        """
        vs = self.vs

        # 1) Try high-level similarity_search_by_vector(embedding, k) -> list[Document]
        try:
            if hasattr(vs, "similarity_search_by_vector"):
                # langchain Chroma adapter often supports filter argument
                # some versions use 'filter', others 'where'. We'll try 'filter' first if signature matches, else kwargs
                # Actually, standard Langchain interface is similarity_search_by_vector(embedding, k, filter=...)
                docs = vs.similarity_search_by_vector(emb, k=k, filter=filter)
                out = []
                for d in docs:
                    meta = getattr(d, "metadata", {}) or {}
                    cid = meta.get("chunk_id") or meta.get("parent_id")
                    # Some adapters include score in metadata; fallback to 1.0
                    score = float(meta.get("score")) if meta and "score" in meta else 1.0
                    out.append((cid, score, d))
                return out
        except Exception:
            logger.debug("similarity_search_by_vector failed or incompatible.", exc_info=True)

        # 2) Try a query(...) API that returns dict with ids/distances/documents/metadatas
        try:
            if hasattr(vs, "query"):
                # Chroma query(..., where=filter)
                qres = vs.query(query_embeddings=[emb], n_results=k, where=filter)
                # typical shape: {'ids': [[...]], 'distances': [[...]], 'documents': [[...]], 'metadatas': [[...]]}
                ids = qres.get("ids", [[]])[0] if isinstance(qres, dict) else []
                distances = qres.get("distances", [[]])[0] if isinstance(qres, dict) else []
                docs = qres.get("documents", [[]])[0] if isinstance(qres, dict) else []
                metas = qres.get("metadatas", [[]])[0] if isinstance(qres, dict) else []

                out = []
                for i, doc_obj in enumerate(docs):
                    meta = metas[i] if metas and i < len(metas) else {}
                    cid = meta.get("chunk_id") or (ids[i] if ids and i < len(ids) else None)
                    dist = distances[i] if distances and i < len(distances) else None
                    score = _distance_to_similarity(dist) if dist is not None else (meta.get("score") or 1.0)
                    # doc_obj may be raw text or a Document; canonicalize
                    d = _to_document({"page_content": doc_obj, "metadata": meta}) if not isinstance(doc_obj, Document) else doc_obj
                    out.append((cid, float(score), d))
                return out
        except Exception:
            logger.debug("vectorstore.query(...) failed or incompatible.", exc_info=True)

        # 3) Try lower-level collection access if available (best-effort)
        try:
            collection = getattr(vs, "collection", None) or getattr(vs, "_collection", None) or getattr(vs, "client", None)
            if collection:
                # many Chroma clients: collection.query(query_embeddings=[emb], n_results=k)
                # Pass 'where' for filtering
                qres = collection.query(query_embeddings=[emb], n_results=k, where=filter)
                ids = qres.get("ids", [[]])[0]
                distances = qres.get("distances", [[]])[0]
                docs = qres.get("documents", [[]])[0]
                metas = qres.get("metadatas", [[]])[0]
                out = []
                for i, doc_obj in enumerate(docs):
                    meta = metas[i] if metas and i < len(metas) else {}
                    cid = meta.get("chunk_id") or (ids[i] if ids and i < len(ids) else None)
                    dist = distances[i] if distances and i < len(distances) else None
                    score = _distance_to_similarity(dist) if dist is not None else (meta.get("score") or 1.0)
                    d = _to_document({"page_content": doc_obj, "metadata": meta}) if not isinstance(doc_obj, Document) else doc_obj
                    out.append((cid, float(score), d))
                return out
        except Exception:
            logger.debug("lower-level collection.query failed.", exc_info=True)

        # 4) Last resort: return empty to let caller handle
        logger.error("DenseRetriever: vectorstore query failed for all fallbacks.")
        return []


# ------------------------------
# Graph Retriever
# ------------------------------
class GraphRetriever(BaseRetriever):
    """
    Expands the retrieval set using semantic relationships in a Knowledge Graph.
    
    This retriever takes initial seed nodes and traverses the graph to 
    discover related concepts that might not have high lexical or 
    semantic overlap with the query but are logically connected.
    """
    def __init__(self, kg_indexer: Any, vectorstore: Optional[Any] = None):
        """
        Initializes with a Graph Indexer and an optional vectorstore for hydration.
        """
        self.kg = kg_indexer
        self.vs = vectorstore

    def retrieve(self, node_ids: List[str], depth: int = 2, top_k: int = 15, chat_id: Optional[int] = None) -> List[Tuple[str, float, Optional[Document]]]:
        """
        Recursive expansion from node_ids.
        """
        results = []
        seen = set(node_ids)
        neighbor_ids_to_fetch = []
        neighbor_weights = {}

        # 1. Multi-Hop Traversal
        current_layer = list(node_ids)
        for d in range(depth):
            next_layer = []
            for nid in current_layer:
                neighbors = self.kg.neighbors(nid, top_k=top_k)
                for nbr in neighbors:
                    nnid = nbr["node_id"]
                    if nnid not in seen:
                        # Permissive chat_id filtering
                        if chat_id is not None:
                            meta = nbr.get("metadata", {}) or {}
                            nbr_chat = meta.get("chat_id")
                            # If it has a different chat_id, skip. If it has NO chat_id, allow (legacy/global)
                            if nbr_chat is not None and int(nbr_chat) != int(chat_id):
                                continue
                        
                        if nnid not in neighbor_weights:
                            # Weight decays with depth
                            weight = nbr["weight"] * (0.8 ** d)
                            neighbor_weights[nnid] = weight
                            neighbor_ids_to_fetch.append(nnid)
                            next_layer.append(nnid)
                            seen.add(nnid)
            current_layer = next_layer
            if not current_layer:
                break

        # 2. Fetch Document Content
        fetched_docs = {}
        if self.vs and neighbor_ids_to_fetch:
            try:
                collection = getattr(self.vs, "collection", None) or getattr(self.vs, "_collection", None) or getattr(self.vs, "client", None)
                if collection:
                    # FETCH IN BATCHES to avoid large query limits if any
                    batch_size = 50
                    for i in range(0, len(neighbor_ids_to_fetch), batch_size):
                        batch = neighbor_ids_to_fetch[i:i+batch_size]
                        got = collection.get(ids=batch)
                        g_ids = got.get("ids", [])
                        g_texts = got.get("documents", [])
                        g_metas = got.get("metadatas", [])
                        
                        for j, gid in enumerate(g_ids):
                            txt = g_texts[j]
                            meta = g_metas[j] if g_metas else {}
                            if txt:
                                fetched_docs[gid] = Document(page_content=txt, metadata=meta)
            except Exception as e:
                logger.warning(f"GraphRetriever: Failed to fetch docs: {e}")

        # 3. Assemble Results
        for nnid in neighbor_ids_to_fetch:
            doc = fetched_docs.get(nnid)
            if doc:
                doc.metadata["retrieval_origin"] = "graph"
                doc.metadata["graph_depth_score"] = neighbor_weights[nnid]
                results.append((nnid, neighbor_weights[nnid], doc))
        
        # Sort by weight contribution
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

class WebRetriever:
    """
    Extends retrieval to the open internet for real-time information.
    
    acts as a bridge to search engines, ensuring the system can answer questions about 
    events or data not present in the local index.
    """

    def __init__(self, tavily_api_key: Optional[str] = None):
        self.tavily = None
        if tavily_api_key and TavilyClient:
            try:
                self.tavily = TavilyClient(api_key=tavily_api_key)
                logger.info("Initialized Tavily Web Search")
            except Exception as e:
                logger.warning(f"Failed to init Tavily: {e}")

    def retrieve(self, query: str, k: int = 10, api_key: Optional[str] = None) -> List[Tuple[str, float, Document]]:
        """
        Perform web search and return standard (cid, score, doc) tuples.
        """
        results = []
        logger.info(f"WebRetriever: Searching for '{query}' (k={k}, HasKey={bool(api_key)})")
        
        # Try Tavily First (Support dynamic key injection)
        client = self.tavily
        if api_key and TavilyClient:
            try:
                client = TavilyClient(api_key=api_key)
                logger.info("WebRetriever: Using dynamic Tavily Key")
            except Exception as e:
                logger.warning(f"Failed to init dynamic Tavily client: {e}")

        if client:
            try:
                logger.info("WebRetriever: Executing Tavily Search...")
                resp = client.search(query=query, search_depth="advanced", max_results=k)
                for i, r in enumerate(resp.get("results", [])):
                    doc = Document(
                        page_content=r.get("content", r.get("snippet", "")),
                        metadata={
                            "source": r.get("url"),
                            "title": r.get("title"),
                            "score": r.get("score", 1.0 - (i * 0.1)),
                            "type": "web",
                            "retrieval_origin": "web"
                        }
                    )
                    results.append((f"web_{i}", r.get("score", 1.0), doc))
                if results:
                    logger.info(f"WebRetriever: Found {len(results)} results from Tavily")
                    return results
                else:
                    logger.info("WebRetriever: Tavily returned 0 results")
            except Exception as e:
                logger.error(f"Tavily search failed: {e}")

        # Fallback to DuckDuckGo
        if DDGS:
            try:
                logger.info("WebRetriever: Falling back to DuckDuckGo Search")
                with DDGS() as ddgs:
                    # 1. Try 'text' search with default backend if lite fails or for variety
                    ddg_results = []
                    try:
                        ddg_results = list(ddgs.text(query, max_results=k))
                        logger.info(f"WebRetriever: DDG Default returned {len(ddg_results)} results")
                    except Exception as e:
                        logger.warning(f"DDG Default search failed: {e}")
                        
                    if not ddg_results:
                        try:
                            ddg_results = list(ddgs.text(query, backend='lite', max_results=k))
                            logger.info(f"WebRetriever: DDG Lite returned {len(ddg_results)} results")
                        except: pass

                    for i, r in enumerate(ddg_results):
                        doc = Document(
                            page_content=r.get("body", r.get("snippet", "")),
                            metadata={
                                "source": r.get("href") or r.get("url"),
                                "title": r.get("title"),
                                "type": "web",
                                "retrieval_origin": "web"
                            }
                        )
                        score = 1.0 - (i * 0.05)
                        results.append((f"web_{i}", score, doc))
                
                if results:
                    return results
                
                # 2. Final attempt with 'news'
                logger.info("WebRetriever: Trying DDG News search as final fallback...")
                with DDGS() as ddgs:
                    ddg_news = list(ddgs.news(query, max_results=k))
                    logger.info(f"WebRetriever: DDG News returned {len(ddg_news)} results")
                    for i, r in enumerate(ddg_news):
                        doc = Document(
                            page_content=r.get("body", r.get("snippet", "")),
                            metadata={
                                "source": r.get("url"),
                                "title": r.get("title"),
                                "type": "web",
                                "retrieval_origin": "web"
                            }
                        )
                        results.append((f"web_news_{i}", 1.0 - (i * 0.05), doc))
                    return results
            except Exception as e:
                logger.error(f"DuckDuckGo search failed: {e}")

        return []

class HybridRetriever(BaseRetriever):
    """
    Fuses Dense (Semantic) and Sparse (Lexical) retrieval results.
    
    Uses a weighted ensemble method (alpha blending) to balance the 
    precision of keyword matching with the recall of semantic search.
    """

    def __init__(self, dense: DenseRetriever, sparse: Optional[SparseRetriever] = None, alpha: float = 0.6):
        self.dense = dense
        self.sparse = sparse
        self.alpha = float(alpha)

    def retrieve(self, query: str, k: int = 10, dense_k: int = 50, sparse_k: int = 200, chat_id: Optional[int] = None, alpha: Optional[float] = None) -> List[Tuple[str, float, Optional[Document]]]:
        # Prepare filter for dense
        dense_filter = {"chat_id": chat_id} if chat_id is not None else None
        
        dense_hits = self.dense.retrieve_by_text(query, k=dense_k, filter=dense_filter)  # list[(cid, score, doc)]
        dense_ids = [h[0] for h in dense_hits]
        dense_scores = [h[1] for h in dense_hits]
        dense_norm = _minmax_normalize(dense_scores) if len(dense_scores) else np.array([])
        
        # Use dynamic alpha if provided
        curr_alpha = float(alpha if alpha is not None else self.alpha)

        sparse_map = {}
        sparse_docs = {}
        if self.sparse:
            # Pass chat_id to sparse retriever for post-filtering
            sparse_hits = self.sparse.retrieve(query, k=sparse_k, chat_id=chat_id)
            sparse_ids = [h[0] for h in sparse_hits]
            sparse_scores = [h[1] for h in sparse_hits]
            sparse_norm = _minmax_normalize(sparse_scores) if len(sparse_scores) else np.array([])
            for i, sid in enumerate(sparse_ids):
                sparse_map[sid] = float(sparse_norm[i] if sparse_norm.size else sparse_scores[i])
                sparse_docs[sid] = sparse_hits[i][2]

        score_map = {}
        doc_example = {}

        # dense contribution
        for i, cid in enumerate(dense_ids):
            sc = float(dense_norm[i]) if dense_norm.size else float(dense_scores[i])
            score_map[cid] = score_map.get(cid, 0.0) + curr_alpha * sc
            doc_example[cid] = dense_hits[i][2]

        # sparse contribution
        for cid, s_norm in sparse_map.items():
            score_map[cid] = score_map.get(cid, 0.0) + (1.0 - curr_alpha) * float(s_norm)
            if cid not in doc_example:
                doc_example[cid] = sparse_docs.get(cid)

        # return top-k
        ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:k]
        out = [(cid, float(score), doc_example.get(cid)) for cid, score in ranked]
        return out

class RetrievalPipeline:
    """
    The central coordinator for the retrieval stage.
    
    Orchestrates multiple retrieval engines (Dense, Sparse, Graph, Web) 
    and handles complex post-retrieval logic like parent content hydration 
    to provide the LLM with maximum context quality.
    """

    def __init__(self, config: RetrievalConfig, sparse_index: Optional[SparseRetriever] = None, kg_index: Optional[Any] = None, web_retriever: Optional[WebRetriever] = None, alpha: float = 0.6):
        self.config = config
        self.vs = config.get_vectorstore()
        self.embedding_model = config.embedding_model
        self.dense = DenseRetriever(self.vs, self.embedding_model)
        self.sparse = sparse_index
        self.web = web_retriever
        self.kg_retriever = GraphRetriever(kg_index, vectorstore=self.vs) if kg_index else None
        self.hybrid = HybridRetriever(self.dense, self.sparse, alpha=alpha) if self.sparse else None

    def _hydrate_parents(self, doc_map: Dict[str, Document]):
        """
        Fetch parent chunks for any child documents in the map and replace their content.
        """
        if not self.vs or not doc_map:
            return

        collection = getattr(self.vs, "collection", None) or getattr(self.vs, "_collection", None) or getattr(self.vs, "client", None)
        if not collection:
            return

        child_to_parent = {}
        for cid, doc in doc_map.items():
            if doc and doc.metadata.get("node_type") == "child":
                pid = doc.metadata.get("parent_id")
                if pid and pid not in doc_map:
                    child_to_parent[cid] = pid
        
        if not child_to_parent:
            return

        unique_pids = list(set(child_to_parent.values()))
        batch_size = 50
        parents_fetched = {}
        
        try:
            for i in range(0, len(unique_pids), batch_size):
                batch = unique_pids[i:i+batch_size]
                got = collection.get(ids=batch)
                ids = got.get("ids", [])
                texts = got.get("documents", [])
                metas = got.get("metadatas", [])
                for j, pid in enumerate(ids):
                    if texts[j]:
                        parents_fetched[pid] = (texts[j], metas[j] if metas else {})
            
            for cid, pid in child_to_parent.items():
                if pid in parents_fetched:
                    p_text, p_meta = parents_fetched[pid]
                    doc_map[cid].page_content = p_text
                    doc_map[cid].metadata["hydrated_content"] = True
                    doc_map[cid].metadata["parent_id"] = pid
        except Exception as e:
            logger.warning(f"RetrievalPipeline: Hydration failed: {e}")

    def retrieve(self, pre_retrieval_output: Dict, k: int = 10, use_hyde: bool = True, hybrid: bool = True, use_graph: bool = False, chat_id: Optional[int] = None, alpha: Optional[float] = None, tavily_api_key: Optional[str] = None) -> List[Dict]:
        candidates = pre_retrieval_output.get("candidates", [])
        hyde_text = pre_retrieval_output.get("hyde")

        searches: List[Tuple[str, float]] = []
        if use_hyde and hyde_text:
            searches.append((hyde_text, 0.5))
        for c in candidates:
            searches.append((c.get("text", ""), float(c.get("weight", 0.1))))

        agg_scores: Dict[str, float] = {}
        example_doc: Dict[str, Document] = {}

        # Dense filter
        dense_filter = {"chat_id": chat_id} if chat_id is not None else None

        for i, (text, weight) in enumerate(searches):
            if not text:
                continue
            
            logger.info(f"RetrievalPipeline: Processing candidate {i} - Type: {'HyDE' if i==0 and use_hyde else 'Standard'}")
            
            # Identify if this search item came from a WEB candidate
            is_web_item = False
            if i >= (1 if (use_hyde and hyde_text) else 0):
                c_idx = i - (1 if (use_hyde and hyde_text) else 0)
                if c_idx < len(candidates) and candidates[c_idx].get("type") == "web":
                    is_web_item = True
                    logger.info(f"RetrievalPipeline: Candidate {i} identified as WEB type")

            # --- WEB RETRIEVAL ---
            if is_web_item and self.web:
                logger.info(f"RetrievalPipeline: Triggering WebRetriever for '{text}'")
                web_hits = self.web.retrieve(text, k=k, api_key=tavily_api_key)
                logger.info(f"RetrievalPipeline: WebRetriever returned {len(web_hits)} hits")
                for cid, sc, doc in web_hits:
                    agg_scores[cid] = agg_scores.get(cid, 0.0) + weight * sc
                    if cid not in example_doc:
                        example_doc[cid] = doc
                continue # Skip internal search for this specific web query candidate
            
            # --- INTERNAL RETRIEVAL ---
            logger.info(f"RetrievalPipeline: Triggering Internal Retrieval for '{text}' (Hybrid={hybrid})")
            if hybrid and self.hybrid:
                hits = self.hybrid.retrieve(text, k=max(50, k), chat_id=chat_id, alpha=alpha)
                logger.info(f"RetrievalPipeline: Hybrid search returned {len(hits)} hits")
                for cid, sc, doc in hits:
                    if cid is None:
                        continue
                    if doc:
                        doc.metadata["retrieval_origin"] = "hybrid"
                    agg_scores[cid] = agg_scores.get(cid, 0.0) + weight * sc
                    if cid not in example_doc and doc is not None:
                        example_doc[cid] = doc
            else:
                hits = self.dense.retrieve_by_text(text, k=max(50, k), filter=dense_filter)
                ids = [h[0] for h in hits]
                scores = [h[1] for h in hits]
                norm = _minmax_normalize(scores) if len(scores) else np.array([])
                for i, cid in enumerate(ids):
                    if cid is None:
                        continue
                    sc = float(norm[i]) if norm.size else float(scores[i])
                    agg_scores[cid] = agg_scores.get(cid, 0.0) + weight * sc
                    if cid not in example_doc:
                        doc = hits[i][2]
                        if doc:
                            doc.metadata["retrieval_origin"] = "vector"
                        example_doc[cid] = doc

        # Graph expansion if requested (Deep Intelligence / Connect Dots)
        if use_graph and self.kg_retriever:
            # Expand from a broader set of initial hits
            top_ids = sorted(agg_scores.items(), key=lambda x: x[1], reverse=True)[:15]
            logger.info(f"RetrievalPipeline: Expanding from {len(top_ids)} top nodes via Knowledge Graph")
            graph_hits = self.kg_retriever.retrieve([tid for tid, _ in top_ids], chat_id=chat_id)
            
            logger.info(f"RetrievalPipeline: Graph expansion found {len(graph_hits)} new related nodes")
            for g_cid, g_sc, g_doc in graph_hits:
                # Add graph hits with a significant contribution (0.6 * g_sc)
                agg_scores[g_cid] = agg_scores.get(g_cid, 0.0) + 0.6 * g_sc
                if g_cid in example_doc:
                    # Mark as multi-origin
                    if "graph" not in str(example_doc[g_cid].metadata.get("retrieval_origin", "")):
                        example_doc[g_cid].metadata["retrieval_origin"] += " + graph"
                else:
                    # VITAL FIX: Actually add the new document if it's new
                    if g_doc:
                        example_doc[g_cid] = g_doc
                        logger.debug(f"RetrievalPipeline: Added new graph-discovered node: {g_cid}")

        # Global hydration step to ensure all child nodes have parent context
        self._hydrate_parents(example_doc)

        # rank final aggregated scores and return top-k with example doc
        ranked = sorted(agg_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        
        # Final Normalization refinement:
        # Instead of relative to max, we want to see high vs low.
        if ranked:
            max_sc = ranked[0][1]
            min_sc = ranked[-1][1]
            range_sc = max_sc - min_sc
            
            out = []
            for cid, score in ranked:
                # If there's a range, normalize within that range but keep it > 0.4 for visibility
                if range_sc > 0.1:
                    norm = 0.5 + (0.5 * (score - min_sc) / range_sc)
                else:
                    norm = min(1.0, score / (max_sc if max_sc > 0 else 1.0))
                
                out.append({
                    "chunk_id": cid,
                    "score": float(norm),
                    "example_doc": example_doc.get(cid)
                })
            return out
        return []

def load_chunks_from_docstore(docstore_path: str) -> List[Document]:
    """
    docstore.json expected format:
      { "<chunk_id>": { "type": "child", "text": "...", "metadata": {...} }, ... }
    Returns a list of langchain Document objects for child chunks.
    """
    with open(docstore_path, "r", encoding="utf-8") as f:
        ds = json.load(f)
    docs: List[Document] = []
    for doc_id, entry in ds.items():
        if entry.get("type") != "child":
            continue
        meta = dict(entry.get("metadata", {}))
        meta["chunk_id"] = doc_id
        docs.append(Document(page_content=entry.get("text", "") or entry.get("summary", ""), metadata=meta))
    return docs
