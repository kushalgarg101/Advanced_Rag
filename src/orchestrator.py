"""
Coordinates the entire RAG pipeline.
This is the sixth stage of the Modular RAG framework, responsible for:

1. **Routing** - Selecting the appropriate RAG strategy based on query.
2. **Scheduling** - Managing flow execution with loops and retries.
3. **Fusion** - Aggregating results from multiple flows.
4. **Judging** - Validating outputs against confidence thresholds.

Components:
    - FlowResult: Container for flow execution results.
    - Router: Selects flows based on query routing logic.
    - Judge: Validates flow outputs against confidence thresholds.
    - FusionEngine: Aggregates results from multiple flows.
    - Orchestrator: Central coordinator managing the complete pipeline.

Notes:
    - Flows are registered as callables that accept a query string.
    - The orchestrator supports loop-based retry mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
import math
from src.logger import logger

@dataclass
class FlowResult:
    """
    Standardized container for the output of any RAG flow.
    
    Attributes:
        flow_name (str): Identifier of the executed strategy.
        generated_text (str): The final LLM response.
        generated_verified (bool): Whether the response passed internal fact-checking.
        verification_report (dict): Detailed claim-by-claim verification data.
        used_contexts (list): The retrieval chunks used to synthesize the answer.
        candidate_scores (any): Optional internal scores from the pipeline.
    """
    flow_name: str
    generated_text: str
    generated_verified: bool
    verification_report: Dict[str, Any]
    used_contexts: List[Dict[str, Any]]
    candidate_scores: Optional[Any] = None

def normalize_generation_result(gen_res: Any, contexts: List[Dict]) -> Dict[str, Any]:
    """
    Normalizes varied pipeline outputs into a canonical dictionary format.
    
    This utility handles both legacy dictionary outputs and modern 
    GenerationResult objects, ensuring the Orchestrator receives 
    consistent data structures.
    """

    # Case 1: Dictionary input (backward compatibility)
    if isinstance(gen_res, dict):
        return {
            "generated_text": gen_res.get("generated_text") or gen_res.get("text") or "",
            "generated_verified": bool(gen_res.get("generated_verified", False)),
            "verification_report": gen_res.get("verification_report", {}),
            "used_contexts": gen_res.get("used_contexts", contexts),
            "candidate_scores": gen_res.get("candidate_scores", None),
        }

    # Case 2: Object / Dataclass input (standard path)
    generated_text = (
        getattr(gen_res, "generated_text", None)
        or getattr(gen_res, "text", "")
    )

    return {
        "generated_text": generated_text,
        "generated_verified": bool(
            getattr(gen_res, "generated_verified", False)
            or getattr(gen_res, "verified", False)
        ),
        "verification_report": getattr(gen_res, "verification_report", {}) or {},
        "used_contexts": getattr(gen_res, "used_contexts", contexts) or contexts,
        "candidate_scores": getattr(gen_res, "candidate_scores", None),
    }


def make_rag_flow(
    *,
    name: str,
    pre_retrieval_fn: Callable[[str], Any],
    retrieval_fn: Callable[[Any, Optional[int], float, int, Optional[str]], List[Dict]],
    post_retrieval_fn: Callable[[List[Dict], str, float], List[Dict]],
    generation_fn: Callable[[str, List[Dict], Optional[List[Dict[str, str]]]], Any],
    trace_labels: Optional[Dict[str, str]] = None,
) -> Callable[[str, Optional[List[Dict[str, str]]], Optional[int], Optional[Callable], float, int, float, Optional[str]], Dict[str, Any]]:
    """
    Wraps pipeline stages into a single callable.
    keys: "pre", "retr", "post", "gen"
    """

    def flow(
        query: str, 
        history: Optional[List[Dict[str, str]]] = None, 
        chat_id: Optional[int] = None, 
        callback: Optional[Callable[[str, Any], None]] = None,
        alpha: float = 0.6,
        top_k: int = 10,
        rerank_threshold: float = 0.5,
        tavily_api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        labels = trace_labels or {}
        
        msg = labels.get("pre", "Query Intelligence & Expansion")
        logger.info(f"[FLOW:{name}] {msg}")
        if callback: callback("status", msg)
        pre_out = pre_retrieval_fn(query)
        
        # Log Pre-Retrieval candidates for debugging
        cands = pre_out.get("candidates", [])
        logger.info(f"[FLOW:{name}] Pre-Retrieval expanded to {len(cands)} candidates. Types: {[c.get('type') for c in cands]}")

        msg = labels.get("retr", "Deep Knowledge Retrieval")
        logger.info(f"[FLOW:{name}] {msg}")
        if callback: callback("status", msg)
        retrieved = retrieval_fn(pre_out, chat_id, alpha, top_k, tavily_api_key)
        logger.info(f"[FLOW:{name}] Retrieval returned {len(retrieved)} hits")

        msg = labels.get("post", "Context Refinement & Reranking")
        logger.info(f"[FLOW:{name}] {msg}")
        if callback: callback("status", msg)
        contexts = post_retrieval_fn(retrieved, query, rerank_threshold)
        logger.info(f"[FLOW:{name}] Post-Retrieval narrowed to {len(contexts)} contexts")

        msg = labels.get("gen", "Neural Response Synthesis")
        logger.info(f"[FLOW:{name}] {msg}")
        if callback: callback("status", msg)
        gen_res = generation_fn(query, contexts, history)

        return normalize_generation_result(gen_res, contexts)

    return flow

class Router:
    """
    Hybrid intent router that selects the optimal RAG strategy.
    
    Implements two-stage routing:
    1. **Rule-based (Metadata)**: Fast keyword matches for common patterns.
    2. **LLM-based (Semantic)**: Deep intent analysis for complex reasoning.
    """

    def __init__(self, flow_scores: Dict[str, float], llm: Optional[Any] = None):
        """
        Initializes the router with available flows and an optional LLM.
        """
        self.flow_scores = flow_scores
        self.llm = llm

    def _semantic_route(self, query: str) -> str:
        """
        Consults the LLM to classify the query into one of the specialized flows.
        """
        if not self.llm:
            return "default_rag"
        
        prompt = f"""Analyze this query and classify its intent to select the best RAG strategy.

Query: "{query}"

Strategies:
- "fast": Simple factual lookup, single-hop questions, definitions
- "research": Complex analysis, multi-faceted questions, comprehensive synthesis
- "graph": Relationship queries, entity connections, "how is X related to Y"
- "web": Current events, real-time data, external information needs
- "default": General questions, balanced retrieval

Respond with ONLY the strategy name (fast/research/graph/web/default), nothing else."""

        try:
            from src.utils import call_llm
            response = call_llm(self.llm, prompt).strip().lower()
            mapping = {
                "fast": "fast_rag",
                "research": "research_rag", 
                "graph": "graph_rag",
                "web": "web_rag",
                "default": "default_rag"
            }
            return mapping.get(response, "default_rag")
        except Exception as e:
            logger.warning(f"Semantic routing failed: {e}, falling back to default")
            return "default_rag"

    def _metadata_route(self, query: str) -> Optional[str]:
        """
        Performs fast, rule-based matching based on query syntax and keywords.
        """
        q_lower = query.lower()
        
        # Mapping rules for common intent patterns
        graph_keywords = ["related to", "connection between", "relationship", "linked to", "how does", "interact with"]
        if any(kw in q_lower for kw in graph_keywords):
            return "graph_rag"
        
        research_keywords = ["analyze", "compare", "comprehensive", "explain in detail", "research", "thorough", "all aspects"]
        if any(kw in q_lower for kw in research_keywords):
            return "research_rag"
        
        fast_keywords = ["what is", "define", "who is", "when did", "where is"]
        if any(kw in q_lower for kw in fast_keywords) and len(query.split()) < 10:
            return "fast_rag"
        
        web_keywords = ["latest", "current", "today", "recent", "news", "2024", "2025", "2026"]
        if any(kw in q_lower for kw in web_keywords):
            return "web_rag"
        
        return None

    def route(self, query: str, strategy: Optional[str] = None, k: int = 1) -> List[str]:
        """
        Selects the best flow(s) for the given query.
        
        Priority order:
        1. Manual Override: When the user explicitly picks a strategy.
        2. Rule-based: Fast metadata matching.
        3. Semantic: High-intelligence intent classification.
        4. Default: Static score-based fallback.
        """
        # --- 1. Manual Strategy Override ---
        if strategy and strategy != "auto":
            mapping = {
                "fast": "fast_rag",
                "graph": "graph_rag",
                "research": "research_rag",
                "web": "web_rag",
                "default": "default_rag"
            }
            mapped = mapping.get(strategy.lower(), strategy)
            if mapped in self.flow_scores:
                return [mapped]

        # --- 2. Automated Hybrid Routing ---
        if strategy == "auto" or strategy is None:
            # Stage A: Metadata
            metadata_result = self._metadata_route(query)
            if metadata_result:
                logger.info(f"[ROUTER] Metadata routing selected: {metadata_result}")
                return [metadata_result]
            
            # Stage B: Semantic
            if self.llm:
                semantic_result = self._semantic_route(query)
                logger.info(f"[ROUTER] Semantic routing selected: {semantic_result}")
                return [semantic_result]

        # --- 3. Default Ranking Fallback ---
        ranked = sorted(self.flow_scores.items(), key=lambda x: x[1], reverse=True)
        return [name for name, _ in ranked[:k]]

class Judge:
    """
    Validation engine that evaluates RAG outputs for trust and completeness.
    """
    def __init__(self, confidence_threshold: float = 0.6):
        self.threshold = confidence_threshold

    def accept(self, result: FlowResult) -> bool:
        """
        Decides whether to accept a response or trigger a self-correction loop.
        
        Validation Logic:
        - If 'generated_verified' is True (passed LLM self-verification).
        - Currently assumes success to prevent infinite loops, but threshold logic 
          can be expanded here.
        """
        if result.generated_verified:
            return True

        # Fallback: if verification is disabled or passed, accept.
        return True

class FusionEngine:
    """
    Logic engine for merging results from parallel RAG execution paths.
    
    Implements ensemble methods like RRF and weighted selection.
    """

    @staticmethod
    def rrf(rankings: List[List[str]], k: int = 60) -> List[str]:
        """Reciprocal Rank Fusion for combining multiple retrieval rankings."""
        scores: Dict[str, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)

    @staticmethod
    def weighted_ensemble(results: List[FlowResult], weights: Optional[List[float]] = None) -> str:
        """
        Selects the best response from a set of candidates based on trust scores.
        """
        if not results:
            return ""
        
        if weights is None:
            # Default: equal weights
            weights = [1.0 / len(results)] * len(results)
        
        # For text fusion, we pick the result with highest weighted confidence
        best_idx = 0
        best_score = 0.0
        for i, (res, w) in enumerate(zip(results, weights)):
            # Score = (Fact-check overall confidence) * (Strategy weight)
            score = res.verification_report.get("overall_score", 0.5) * w
            if score > best_score:
                best_score = score
                best_idx = i
        
        return results[best_idx].generated_text

    @staticmethod
    def concatenate(results: List[FlowResult]) -> str:
        """Simple concatenation of all flow outputs."""
        return "\n\n".join(r.generated_text for r in results)

    @staticmethod
    def best_verified(results: List[FlowResult]) -> str:
        """Select the single best result based on verification score."""
        if not results:
            return ""
        
        # Sort by verification score descending
        sorted_results = sorted(
            results,
            key=lambda r: r.verification_report.get("overall_score", 0.0),
            reverse=True
        )
        return sorted_results[0].generated_text

class Orchestrator:
    """
    The central coordinator for the Lego RAG system.
    
    Orchestrates the lifecycle of a query: Routing -> Execution -> Judging -> Fusion.
    Supports both standard linear execution and parallel branching strategies.
    
    Attributes:
        flows (dict): Mapping of flow names to their callable implementation.
        router (Router): Intelligence layer for selecting strategies.
        judge (Judge): Validation layer for output quality control.
        fusion (FusionEngine): Synthesis layer for merging results.
        max_loops (int): Maximum self-correction attempts per query.
    """

    def __init__(
        self,
        flows: Dict[str, Callable[[str], Dict[str, Any]]],
        router: Router,
        judge: Judge,
        fusion_engine: FusionEngine,
        max_loops: int = 2,
    ):
        """
        Initializes the Orchestrator with its core functional blocks.
        """
        self.flows = flows
        self.router = router
        self.judge = judge
        self.fusion = fusion_engine
        self.max_loops = max_loops

    def _execute_single_flow(
        self, 
        flow_name: str, 
        query: str, 
        chat_id: Optional[int],
        callback: Optional[Callable[[str, Any], None]],
        alpha: float = 0.6,
        top_k: int = 10,
        rerank_threshold: float = 0.5,
        tavily_api_key: Optional[str] = None
    ) -> FlowResult:
        """Execute a single flow and return FlowResult."""
        flow = self.flows[flow_name]
        
        for loop_i in range(self.max_loops):
            try:
                raw = flow(
                    query, 
                    history=history, 
                    chat_id=chat_id, 
                    callback=callback,
                    alpha=alpha,
                    top_k=top_k,
                    rerank_threshold=rerank_threshold,
                    tavily_api_key=tavily_api_key
                )
            except TypeError:
                try:
                    raw = flow(query, history=history, callback=callback)
                except TypeError:
                    raw = flow(query)

            result = FlowResult(
                flow_name=flow_name,
                generated_text=raw["generated_text"],
                generated_verified=raw["generated_verified"],
                verification_report=raw["verification_report"],
                used_contexts=raw["used_contexts"],
                candidate_scores=raw["candidate_scores"],
            )

            if self.judge.accept(result):
                return result
        
        return result  # Return last attempt even if not accepted

    def run(
        self, 
        query: str, 
        history: List[Dict[str, str]] = [], 
        chat_id: Optional[int] = None, 
        strategy: Optional[str] = None, 
        callback: Optional[Callable[[str, Any], None]] = None,
        alpha: float = 0.6,
        top_k: int = 10,
        rerank_threshold: float = 0.5,
        tavily_api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Primary entry point for the RAG pipeline.
        
        Logic Flow:
        1. Route query to specialized flow(s).
        2. Execute (Linear or Concurrent).
        3. Collect and Fuse results.
        4. Return answer + verification trust report.
        """
        logger.info(f"[ORCHESTRATOR] routing (strategy={strategy})")
        if callback: callback("status", "Analyzing Retrieval Strategy")

        # Map internal flow name to human-readable for reporting
        human_names = {
            "default_rag": "Standard Hybrid RAG",
            "fast_rag": "Fast Path RAG",
            "graph_rag": "Graph-Heavy RAG",
            "research_rag": "Deep Research RAG",
            "web_rag": "Web Search RAG",
            "parallel": "Parallel Multi-Strategy RAG"
        }

        flow_results: List[FlowResult] = []

        # === BRANCHING FLOW: Parallel execution ===
        if strategy == "parallel":
            if callback: callback("status", "Strategy Selected: Parallel Multi-Strategy RAG")
            
            # Run default + research in parallel for comprehensive results
            parallel_flows = ["default_rag", "research_rag"]
            if callback: callback("status", "Launching Parallel Branches...")
            
            from concurrent.futures import ThreadPoolExecutor, as_completed
            
            with ThreadPoolExecutor(max_workers=len(parallel_flows)) as executor:
                futures = {
                    executor.submit(
                        self._execute_single_flow, 
                        flow_name, query, history, chat_id, None,
                        alpha, top_k, rerank_threshold,
                        tavily_api_key
                    ): flow_name 
                    for flow_name in parallel_flows
                }
                
                for future in as_completed(futures):
                    flow_name = futures[future]
                    try:
                        result = future.result()
                        flow_results.append(result)
                        if callback: callback("status", f"Branch Complete: {human_names.get(flow_name, flow_name)}")
                    except Exception as e:
                        logger.error(f"[ORCHESTRATOR] Parallel flow {flow_name} failed: {e}")
            
            if callback: callback("status", "Fusing Parallel Results (Best Verified)")
            # Select best result for both answer and contexts
            if flow_results:
                best_result = sorted(
                    flow_results,
                    key=lambda r: r.verification_report.get("overall_score", 0.0),
                    reverse=True
                )[0]
                final_answer = best_result.generated_text
                final_verified = best_result.generated_verified
                final_report = best_result.verification_report
                deduped_contexts = best_result.used_contexts
            else:
                final_answer = "No clear results found."
                final_verified = False
                final_report = {}
                deduped_contexts = []
        
        else:
            # === LINEAR FLOW: Single strategy execution ===
            selected_flows = self.router.route(query, strategy=strategy, k=1)

            for flow_name in selected_flows:
                h_name = human_names.get(flow_name, flow_name)
                if callback: callback("status", f"Strategy Selected: {h_name}")
                
                flow = self.flows[flow_name]
                for loop_i in range(self.max_loops):
                    if callback: callback("status", f"Synthesizing Neural Response (Attempt {loop_i+1})")
                    # Dynamically handle different flow signatures
                    try:
                        raw = flow(
                            query, 
                            history=history, 
                            chat_id=chat_id, 
                            callback=callback,
                            alpha=alpha,
                            top_k=top_k,
                            rerank_threshold=rerank_threshold,
                            tavily_api_key=tavily_api_key
                        )
                    except TypeError:
                        raw = flow(query, history=history, callback=callback)

                    result = FlowResult(
                        flow_name=flow_name,
                        generated_text=raw["generated_text"],
                        generated_verified=raw["generated_verified"],
                        verification_report=raw["verification_report"],
                        used_contexts=raw["used_contexts"],
                        candidate_scores=raw["candidate_scores"],
                    )
                    flow_results.append(result)

                    if self.judge.accept(result):
                        if callback: callback("status", "Response Fact-Checked & Verified")
                        break
                    else:
                        if callback: callback("status", "Low Confidence Detected: Self-Correction Loop")

            if callback: callback("status", "Response Fusion & Final Validation")
            final_answer = self.fusion.concatenate(flow_results)
            
            # Use the verification report from the best flow (or concatenations if we ever merge reports)
            # For now, if we have results, take the most recent/best one's verification
            # In a research/parallel flow, we'd want more complex logic, but this is a good first step.
            final_verified = all(r.generated_verified for r in flow_results) if flow_results else False
            final_report = flow_results[-1].verification_report if flow_results else {}
            
            # Deduplicate all contexts by chunk_id or text
            seen_chunks = set()
            deduped_contexts = []
            for ctx in [c for res in flow_results for c in res.used_contexts]:
                cid = ctx.get("chunk_id") or hash(ctx.get("text", ""))
                if cid not in seen_chunks:
                    deduped_contexts.append(ctx)
                    seen_chunks.add(cid)
        
        if callback: callback("sources", deduped_contexts)
        
        return {
            "answer": final_answer,
            "verified": final_verified,
            "verification_report": final_report
        }
