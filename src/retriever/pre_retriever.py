"""
Lego RAG - Pre-Retrieval Module

optimizes user queries before they hit the index.
improve recall and handle complex reasoning tasks.

Core Responsibilities:
1. **Expansion**: Diversifying intent through multi-querying and decomposition.
2. **Transformation**: Re-aligning queries to the index space via HyDE and Step-back.
3. **Structured Construction**: Converting natural language to SQL/Cypher for 
   hybrid DB-Graph lookups.
"""

from typing import List, Dict, Tuple, Optional, Any
from src.logger import logger
from src.utils import call_llm
from src.models import (
    QueryCandidate,
    QueryCandidateType,
    PreRetrievalOutput,
)
import uuid
import re
import json

from langchain_core.language_models.chat_models import BaseChatModel

class QueryExpander:
    """
    Diversifies query intent to increase retrieval recall.
    
    Strategies:
    - **Multi-Query**: Generates semantic paraphrases.
    - **Decomposition**: Breaks complex questions into atomic sub-questions.
    - **CoVe (Verification)**: Scores candidate quality to filter hallucinations.
    """
    def __init__(
        self,
        llm: BaseChatModel,
        max_expansions: int = 3,
        weight_original: float = 0.6,
    ):
        """
        Initializes the expander with an LLM and weighting parameters.
        """
        self.llm = llm
        self.max_expansions = max_expansions
        self.weight_original = float(weight_original)

    def multi_query(self, q: str) -> List[Tuple[str, float]]:
        prompt = (
            f"Generate {self.max_expansions} concise paraphrases or focused variants "
            f"of the following query. Return a JSON array of strings.\n\n"
            f"Query: {json.dumps(q)}"
        )

        response = call_llm(self.llm, prompt)
        variants = self._safe_parse_json_array(response)

        out = [(q, self.weight_original)]
        seen = {self._norm(q)}

        for v in variants:
            if self._norm(v) in seen:
                continue
            out.append((v, (1.0 - self.weight_original) / self.max_expansions))
            seen.add(self._norm(v))

        return out

    def subquery_decompose(self, q: str) -> List[str]:
        prompt = (
            "Decompose the following complex question into simpler sub-questions. "
            "Return a JSON array.\n\n"
            + json.dumps(q)
        )
        response = call_llm(self.llm, prompt)
        return self._safe_parse_json_array(response)

    def chain_of_verification(self, queries: List[str]) -> List[Tuple[str, float]]:
        scored = []

        for q in queries:
            prompt = (
                "Rate how faithful and useful the following query is to the original intent "
                "on a scale from 0 to 1. Return only a number.\n\n"
                + json.dumps(q)
            )
            response = call_llm(self.llm, prompt)
            score = self._safe_parse_score(response)
            scored.append((q, score))

        filtered = [(q, s) for q, s in scored if s > 0.2] or scored
        total = sum(s for _, s in filtered) or 1.0

        return [(q, s / total) for q, s in filtered]

    # ---------------- helpers ----------------

    def _safe_parse_json_array(self, text: str) -> List[str]:
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                return [str(x) for x in arr]
        except Exception:
            pass

        return [ln.strip("-• ") for ln in text.splitlines() if ln.strip()]

    def _safe_parse_score(self, text: str) -> float:
        try:
            num = float(re.findall(r"[0-9]*\.?[0-9]+", text)[0])
            return max(0.0, min(1.0, num))
        except Exception:
            return 0.0

    def _norm(self, t: str) -> str:
        return re.sub(r"\s+", " ", t.lower().strip())

class QueryTransformer:
    """
    Alters query structure to improve semantic alignment with indexed documents.
    
    Strategies:
    - **HyDE**: Generates a 'hypothetical answer' to map query space to document space.
    - **Step-back**: Generalizes a specific query into a broader concept.
    """
    def __init__(self, llm: BaseChatModel):
        self.llm = llm

    def rewrite(self, q: str, domain_hint: str = "") -> str:
        """Standard query normalization and improvement pass."""
        prompt = (
            "Rewrite the following query to maximize retrieval quality. "
            "Keep it concise.\n\n"
            f"Query: {json.dumps(q)}\nContext: {json.dumps(domain_hint)}"
        )
        return call_llm(self.llm, prompt)

    def hyde(self, q: str) -> str:
        prompt = (
            "Write a concise hypothetical answer (1–3 sentences) that a relevant document "
            "might contain for the following question.\n\n"
            + json.dumps(q)
        )
        return call_llm(self.llm, prompt)

    def step_back(self, q: str) -> str:
        prompt = (
            "Write one high-level conceptual question that captures the broader idea "
            "behind the following query.\n\n"
            + json.dumps(q)
        )
        return call_llm(self.llm, prompt)

class QueryConstructor:
    """
    Converts natural language into structured queries for DB/Graph engines.
    
    Supports:
    - **Text-to-SQL**: For relational knowledge lookup.
    - **Text-to-Cypher**: For entity-relationship navigation in Neo4j.
    """
    
    def __init__(self, llm: Optional[BaseChatModel] = None):
        self.llm = llm

    def to_sql(
        self,
        q: str,
        table_schemas: Optional[Dict[str, List[str]]] = None,
    ) -> str:
        if self.llm:
            prompt = (
                "Translate the following request into a SAFE SQL SELECT query. "
                "Use the provided schema. Return only SQL.\n\n"
                f"Schema: {json.dumps(table_schemas or {})}\n\n"
                f"Request: {json.dumps(q)}"
            )
            return call_llm(self.llm, prompt)

        # deterministic fallback
        table = next(iter(table_schemas or {"documents": ["text"]}))
        column = (table_schemas or {"documents": ["text"]})[table][0]
        esc = q.replace("'", "''")

        return (
            f"SELECT * FROM {table} "
            f"WHERE {column} ILIKE '%{esc}%' "
            f"LIMIT 100;"
        )

    def to_cypher(
        self,
        q: str,
        node_types: Optional[List[str]] = None,
        relationship_types: Optional[List[str]] = None,
    ) -> str:
        """
        Convert natural language to Cypher query for Knowledge Graph retrieval.
        
        Args:
            q: Natural language query
            node_types: Available node labels (e.g., ["Document", "Entity", "Concept"])
            relationship_types: Available relationship types (e.g., ["MENTIONS", "RELATED_TO"])
        
        Returns:
            Cypher query string
        """
        if self.llm:
            schema_info = {
                "node_types": node_types or ["Document", "Chunk", "Entity"],
                "relationship_types": relationship_types or ["CONTAINS", "MENTIONS", "RELATED_TO", "SIMILAR_TO"]
            }
            prompt = (
                "Translate the following request into a Cypher query for Neo4j. "
                "Use the provided schema. Return only the Cypher query.\n\n"
                f"Schema: {json.dumps(schema_info)}\n\n"
                f"Request: {json.dumps(q)}\n\n"
                "Guidelines:\n"
                "- Use MATCH to find patterns\n"
                "- Use WHERE for filtering\n"
                "- Use RETURN to specify output\n"
                "- Limit results to 50"
            )
            return call_llm(self.llm, prompt)

        # Deterministic fallback: simple entity search
        # Extract potential entity from query
        words = q.split()
        entity_hint = " ".join([w for w in words if w[0].isupper()]) if words else q[:50]
        esc = entity_hint.replace("'", "\\'")
        
        return (
            f"MATCH (n) "
            f"WHERE n.text CONTAINS '{esc}' OR n.name CONTAINS '{esc}' "
            f"RETURN n LIMIT 50"
        )

class PreRetrievalPipeline:
    """
    Standard interface for the query optimization stage.
    """
    def __init__(self, llm: BaseChatModel):
        """
        Assembles all pre-retrieval functional blocks.
        """
        self.expander = QueryExpander(llm)
        self.transformer = QueryTransformer(llm)
        self.constructor = QueryConstructor(llm)

    def run(
        self,
        q: str,
        do_hyde: bool = True,
        to_sql: bool = False,
        schema: Optional[Dict] = None,
    ) -> Dict:

        multi = self.expander.multi_query(q)
        subs = self.expander.subquery_decompose(q)

        combined = [t for t, _ in multi] + subs
        verified = self.expander.chain_of_verification(combined)

        candidates = []
        for text, weight in verified:
            rewritten = self.transformer.rewrite(text)
            candidates.append({
                "id": str(uuid.uuid4()),
                "original": text,
                "text": rewritten,
                "weight": weight,
                "type": "expanded",
            })

        hyde_text = None
        if do_hyde:
            hyde_text = self.transformer.hyde(q)
            candidates.insert(0, {
                "id": str(uuid.uuid4()),
                "original": q,
                "text": hyde_text,
                "weight": 0.4,
                "type": "hyde",
            })

        total = sum(c["weight"] for c in candidates) or 1.0
        for c in candidates:
            c["weight"] /= total

        sql = self.constructor.to_sql(q, schema) if to_sql else None

        return {
            "candidates": candidates,
            "hyde": hyde_text,
            "sql": sql,
        }
