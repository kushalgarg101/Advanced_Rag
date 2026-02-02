"""

refines and filter the raw retrieval set before it 
reaches the Generation stage.

Core Responsibilities:
1. **Reranking**: Re-ordering hits to prioritize relevance (MMR vs Model-based).
2. **Selection**: LLM-driven filtering of the most promising passages.
3. **Compression**: Reducing token pressure by extracting the most relevant 
   sentences or using LLM-based summarization.
4. **Contradiction Detection**: Identifying and pruning conflicting evidence 
   to maintain answer consistency.
"""

from typing import List, Dict, Optional, Any
import json
import re
import numpy as np

from langchain_core.documents import Document

from src.logger import logger
from src.utils import call_llm

# Attempt to import BaseChatModel for type checking
try:
    from langchain_core.language_models.chat_models import BaseChatModel
except Exception:
    BaseChatModel = None


def _safe_embed(embedding_model: Any, texts: List[str], batch: int = 32) -> List[List[float]]:
    """Encapsulates embedding logic with batching and fallback support."""
    out = []
    if hasattr(embedding_model, "embed_documents"):
        for i in range(0, len(texts), batch):
            out.extend(embedding_model.embed_documents(texts[i:i + batch]))
    elif hasattr(embedding_model, "embed_query"):
        for t in texts:
            out.append(embedding_model.embed_query(t))
    else:
        raise ValueError("embedding_model must implement embed_documents or embed_query")
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Calculates cosine similarity between two vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Reranker:
    """
    Implements advanced re-ordering strategies for retrieval hits.
    
    Supports:
    - **MMR (Maximal Marginal Relevance)**: Balances relevance with diversity.
    - **Model-based Reranking**: Uses an LLM to score passage relevance directly.
    """
    def __init__(self, embedding_model: Any, llm: BaseChatModel, mmr_lambda: float = 0.7):
        if not isinstance(llm, BaseChatModel):
            raise TypeError("Reranker requires llm to be a BaseChatModel instance.")
        self.embedding = embedding_model
        self.llm = llm
        self.lmbda = mmr_lambda

    def mmr_rerank(self, query: str, candidates: List[Dict], k: int) -> List[Dict]:
        """Performs MMR reranking to ensure a diverse and relevant context set."""
        texts = [c["example_doc"].page_content for c in candidates]
        q_vec = np.array(_safe_embed(self.embedding, [query])[0])
        doc_vecs = np.array(_safe_embed(self.embedding, texts))

        sims_q = [cosine(q_vec, d) for d in doc_vecs]
        sims_dd = doc_vecs @ doc_vecs.T

        selected = []
        used = set()

        for _ in range(min(k, len(candidates))):
            scores = []
            for i in range(len(candidates)):
                if i in used:
                    scores.append(-1e9)
                    continue
                diversity = max(sims_dd[i, j] for j in used) if used else 0.0
                score = self.lmbda * sims_q[i] - (1 - self.lmbda) * diversity
                scores.append(score)

            best = int(np.argmax(scores))
            used.add(best)
            selected.append(candidates[best])

        return selected

    def model_rerank(self, query: str, candidates: List[Dict], k: int) -> List[Dict]:
        """Uses an LLM judge to re-score every candidate (High Precision)."""
        scored = []
        for c in candidates:
            prompt = (
                "Rate relevance from 0.0 to 1.0.\n"
                f"Query: {query}\nPassage: {c['example_doc'].page_content}\nScore:"
            )
            s_txt = call_llm(self.llm, prompt)
            s = self._parse(s_txt)
            scored.append((s, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]

    @staticmethod
    def _parse(txt: str) -> float:
        """Parses numeric scores from LLM responses."""
        try:
            v = float(re.findall(r"[0-9]*\.?[0-9]+", txt)[0])
            return max(0.0, min(1.0, v))
        except Exception:
            return 0.0


class Selector:
    """
    Identifies the most promising passages for the final context window.
    """
    def __init__(self, embedding_model: Any, llm: BaseChatModel):
        if not isinstance(llm, BaseChatModel):
            raise TypeError("Selector requires llm to be a BaseChatModel instance.")
        self.embedding = embedding_model
        self.llm = llm

    def embedding_select(self, query: str, candidates: List[Dict], k: int) -> List[Dict]:
        """Simple distance-based selection (Fast)."""
        texts = [c["example_doc"].page_content for c in candidates]
        q = np.array(_safe_embed(self.embedding, [query])[0])
        docs = np.array(_safe_embed(self.embedding, texts))

        sims = [cosine(q, d) for d in docs]
        idxs = np.argsort(sims)[::-1][:k]
        return [candidates[i] for i in idxs]

    def llm_select(self, query: str, candidates: List[Dict], k: int) -> List[Dict]:
        """Reasoning-based selection (Aggressive filtering)."""
        enumerated = [
            f"[{i}] {c['example_doc'].page_content[:300].replace(chr(10), ' ')}"
            for i, c in enumerate(candidates)
        ]

        prompt = (
            "Return a JSON array of indices (0-based) of the most relevant passages.\n\n"
            f"Query: {query}\n\nPassages:\n" + "\n".join(enumerated)
        )

        try:
            arr_txt = call_llm(self.llm, prompt)
            arr = json.loads(arr_txt)
            return [candidates[i] for i in arr[:k] if isinstance(i, int) and 0 <= i < len(candidates)]
        except Exception:
            logger.warning("LLM selection failed, falling back to embeddings")
            return self.embedding_select(query, candidates, k)


class Compressor:
    """
    Reduces the size of retrieved contexts to fit prompt window constraints.
    """
    def __init__(self, llm: BaseChatModel):
        if not isinstance(llm, BaseChatModel):
            raise TypeError("Compressor requires llm to be a BaseChatModel instance.")
        self.llm = llm

    def llm_compress(self, text: str, query: str, pct: float = 0.35) -> str:
        """Uses an LLM to summarize/extract facts ."""
        prompt = (
            f"Compress to ~{int(pct*100)}% preserving facts.\n"
            f"Query: {query}\nText:\n{text}\nCompressed:"
        )
        return call_llm(self.llm, prompt).strip()

    def heuristic_compress(self, text: str, query: str, max_sentences: int = 10) -> str:
        """Extracts key sentences based on keyword overlap (Fast)."""
        sents = re.split(r"(?<=[.!?])\s+", text)
        q = set(re.findall(r"\w+", query.lower()))

        scored = []
        for s in sents:
            overlap = len(q & set(re.findall(r"\w+", s.lower())))
            scored.append((overlap, s))

        scored.sort(key=lambda x: (-x[0]))
        return " ".join(s for _, s in scored[:max_sentences])


class ContradictionDetector:
    """
    Identifies conflicting or outdated information across multi-source hits.
    """
    def __init__(self, llm: BaseChatModel):
        if not isinstance(llm, BaseChatModel):
            raise TypeError("ContradictionDetector requires llm to be a BaseChatModel instance.")
        self.llm = llm

    def detect(self, query: str, candidates: List[Dict]) -> List[int]:
        """Identifies indices of contradicting passages."""
        enumerated = [
            f"[{i}] {c['example_doc'].page_content[:300]}"
            for i, c in enumerate(candidates)
        ]

        prompt = (
            "Return JSON indices of passages contradicting the majority.\n\n"
            f"Query: {query}\n\nPassages:\n" + "\n".join(enumerated)
        )

        try:
            arr_txt = call_llm(self.llm, prompt)
            arr = json.loads(arr_txt)
            return [i for i in arr if isinstance(i, int) and 0 <= i < len(candidates)]
        except Exception:
            return []


class PostRetrievalPipeline:
    """
    Standard interface for refining retrieved contexts.
    """
    def __init__(self, embedding_model: Any, llm: BaseChatModel):
        self.llm = llm
        self.reranker = Reranker(embedding_model, self.llm)
        self.selector = Selector(embedding_model, self.llm)
        self.compressor = Compressor(self.llm)
        self.detector = ContradictionDetector(self.llm)

    def process(
        self,
        retrieved: List[Dict],
        query: str,
        final_k: int = 8,
        rerank: str = "mmr",
        compress: bool = True,
        threshold: float = 0.5,
        skip_selection: bool = False,
    ) -> List[Dict]:
        """
        Executes the full post-retrieval refinement loop.
        """
        if not retrieved:
            return []

        # 1. Deduplicate and filter by score threshold
        seen = set()
        candidates = []
        for r in retrieved:
            if not r.get("example_doc"): continue
            
            sc = float(r.get("score", 0.0))
            if sc < threshold: continue

            cid = r.get("chunk_id") or hash(r["example_doc"].page_content)
            if cid not in seen:
                candidates.append(r)
                seen.add(cid)

        if not candidates: return []
            
        # 2. Reranking (Context Ordering)
        if rerank == "model":
            reranked = self.reranker.model_rerank(query, candidates, k=len(candidates))
        else:
            reranked = self.reranker.mmr_rerank(query, candidates, k=len(candidates))

        # 3. Selection (Focus Improvement)
        if skip_selection:
            selected = reranked[:final_k]
        else:
            selected = self.selector.llm_select(query, reranked, k=max(final_k, 12))

        # 4. Contradiction detection: remove contradicted passages
        drop_idxs = set(self.detector.detect(query, selected))
        selected = [c for i, c in enumerate(selected) if i not in drop_idxs][:final_k]

        # 5. Token Optimization (Compression)
        out = []
        for c in selected:
            text = c["example_doc"].page_content
            if compress:
                try:
                    compressed = self.compressor.llm_compress(text, query)
                    if compressed and len(compressed) < len(text):
                        text = compressed
                except Exception:
                    text = self.compressor.heuristic_compress(text, query)

            out.append({
                "chunk_id": c.get("chunk_id"),
                "score": float(c.get("score", 0.0)),
                "text": text,
                "metadata": c["example_doc"].metadata,
            })

        return out
