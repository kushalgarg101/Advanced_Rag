"""
manages the instantiation and lifecycle of core RAG components.
It implements a singleton pattern for the Orchestrator to ensure models
(embeddings, LLMs) are loaded only once and shared across requests.
"""

from typing import Generator as TypeGenerator, Any
from fastapi import Depends
from sqlalchemy.orm import Session

from src.retriever.pre_retriever import PreRetrievalPipeline
from src.retriever.retriever import RetrievalPipeline, RetrievalConfig, WebRetriever
from src.retriever.post_retriever import PostRetrievalPipeline
from src.generation import GenerationPipeline, Generator as RAGGenerator
from src.orchestrator import Orchestrator, make_rag_flow, Router, Judge, FusionEngine
from src.indexer.indexer import IndexingConfig, KnowledgeGraphIndexer

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from settings import settings
from .database import get_db
from src.logger import logger

# --- Singleton State ---
_orchestrator_instance = None

def reset_orchestrator():
    """
    Resets the Orchestrator singleton.
    
    Useful when settings change or when the index needs a full reload.
    """
    global _orchestrator_instance
    _orchestrator_instance = None
    logger.info("Orchestrator singleton reset.")

def get_orchestrator() -> Orchestrator:
    """
    Dependency provider that returns the global Orchestrator instance.
    
    Initializes all RAG pipelines, retrievers, and flows if they haven't been
    instantiated yet. Configures 5 distinct RAG strategies:
    1. Default: Balanced hybrid search and reranking.
    2. Fast: Optimized for speed, skipping expansion and reranking.
    3. Graph: Entity-centric retrieval via Knowledge Graph traversal.
    4. Research: Decomposes complex queries into deep-dive subqueries.
    5. Web: Augments internal context with real-time Tavily search.
    
    Returns:
        Orchestrator: The fully configured RAG orchestration engine.
    """
    global _orchestrator_instance
    if _orchestrator_instance:
        return _orchestrator_instance

    if not settings.GROQ_API_KEY:
        logger.error("GROQ_API_KEY not found in settings.")
        raise ValueError("GROQ_API_KEY not configured")

    # --- Core Component Initialization ---
    llm = ChatGroq(model="moonshotai/kimi-k2-instruct-0905", temperature=0.0, api_key=settings.GROQ_API_KEY)
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL_PATH)

    pre = PreRetrievalPipeline(llm)
    retr_cfg = RetrievalConfig(
        vectorstore=settings.VECTOR_DB_PATH, 
        embedding_model=embeddings, 
        collection_name=settings.COLLECTION_NAME
    )
    
    # Initialize Web Search capability
    web_retr = WebRetriever(tavily_api_key=settings.TAVILY_API_KEY)
    
    retr = RetrievalPipeline(retr_cfg, sparse_index=None, web_retriever=web_retr, alpha=0.6)
    post = PostRetrievalPipeline(embedding_model=embeddings, llm=llm)
    gen = RAGGenerator(llm=llm)
    gen_pipe = GenerationPipeline(gen)

    # --- Strategy 1: DEFAULT FLOW ---
    rag_flow = make_rag_flow(
        name="default_rag",
        pre_retrieval_fn=pre.run,   
        retrieval_fn=lambda pre_out, chat_id, alpha, k, t_key: retr.retrieve(pre_out, k=k, chat_id=chat_id, alpha=alpha, tavily_api_key=t_key),
        post_retrieval_fn=lambda hits, q, threshold: post.process(hits, q, final_k=8, compress=False, threshold=threshold),  
        generation_fn=gen_pipe.run,
        trace_labels={
            "pre": "Query Intelligence & Expansion",
            "retr": "Hybrid Knowledge Retrieval",
            "post": "Context Refinement & Reranking",
            "gen": "Neural Response Synthesis"
        }
    )

    # --- Strategy 2: FAST FLOW (Optimized for Latency) ---
    def fast_post_process(hits, q, threshold=0.5):
        """Lightweight filtering without neural reranking."""
        out = []
        for h in hits:
            doc = h.get("example_doc")
            if not doc: continue
            if float(h.get("score", 0.0)) < threshold: continue
            out.append({
                "chunk_id": h.get("chunk_id"),
                "score": h.get("score", 0.0),
                "text": doc.page_content,
                "metadata": doc.metadata
            })
        return out[:10]

    fast_flow = make_rag_flow(
        name="fast_rag",
        pre_retrieval_fn=lambda q: {"candidates": [{"text": q, "weight": 1.0, "type": "original"}]},
        retrieval_fn=lambda pre_out, chat_id, alpha, k, t_key: retr.retrieve(pre_out, hybrid=False, k=k, chat_id=chat_id, alpha=alpha, tavily_api_key=t_key),
        post_retrieval_fn=fast_post_process,
        generation_fn=gen_pipe.run,
        trace_labels={
            "pre": "Direct Query (Skipping Expansion)",
            "retr": "Sparse/Dense Retrieval (Fast Path)",
            "post": "Metadata Filtering (No Rerank)",
            "gen": "Rapid Response Generation"
        }
    )

    # --- Strategy 3: GRAPH-HEAVY FLOW (Entity Relationships) ---
    kg_indexed = KnowledgeGraphIndexer(embeddings, settings.KNOWLEDGE_GRAPH_PATH)
    retr_kg = RetrievalPipeline(retr_cfg, sparse_index=None, kg_index=kg_indexed, web_retriever=web_retr)
    graph_flow = make_rag_flow(
        name="graph_rag",
        pre_retrieval_fn=pre.run,
        retrieval_fn=lambda pre_out, chat_id, alpha, k, t_key: retr_kg.retrieve(pre_out, use_graph=True, k=k, chat_id=chat_id, alpha=alpha, tavily_api_key=t_key),
        # More context for graph connections, skip strict selection
        post_retrieval_fn=lambda hits, q, threshold: post.process(hits, q, final_k=15, compress=False, threshold=0.0, skip_selection=True),
        generation_fn=lambda q, ctx, hist: gen_pipe.run(q, ctx, hist, instructions="Provide a comprehensive, detailed answer emphasizing all relationships, entity connections, and shared themes found in the provided context from different sources."),
        trace_labels={
            "pre": "Entity Extraction & Expansion",
            "retr": "Graph Traversal & Vector Search",
            "post": "Context Reranking via Entity Overlap",
            "gen": "Knowledge Graph Synthesis"
        }
    )

    # --- Strategy 4: DEEP RESEARCH FLOW (Multi-hop Reasoning) ---
    def research_pre(q):
        """Decompose query into multiple research vectors."""
        subs = pre.expander.subquery_decompose(q)
        candidates = [{"text": s, "weight": 1.0, "type": "research"} for s in subs[:5]]
        candidates.append({"text": q, "weight": 1.2, "type": "original"})
        return {"candidates": candidates}

    research_flow = make_rag_flow(
        name="research_rag",
        pre_retrieval_fn=research_pre,
        retrieval_fn=lambda pre_out, chat_id, alpha, k, t_key: retr.retrieve(pre_out, k=20, chat_id=chat_id, alpha=alpha, tavily_api_key=t_key),
        # Lower threshold (0.3) and higher final_k (20) to capture more diverse context
        post_retrieval_fn=lambda hits, q, threshold: post.process(hits, q, final_k=20, compress=False, threshold=0.3, skip_selection=True),
        generation_fn=lambda q, ctx, hist: gen_pipe.run(q, ctx, hist, instructions=(
            "You are a research analyst. Provide a comprehensive, multi-paragraph synthesis.\n"
            "REQUIREMENTS:\n"
            "1. Use ALL relevant information from the provided context passages.\n"
            "2. Structure your answer with clear paragraphs covering different aspects.\n"
            "3. Cite sources using [1], [2], etc. for EVERY claim to show which context supports it.\n"
            "4. Do NOT repeat the same information. Synthesize unique insights from each source.\n"
            "5. Aim for a thorough, detailed response of at least 3-4 paragraphs."
        )),
        trace_labels={
            "pre": "Multi-Step Subquery Decomposition",
            "retr": "Deep Context Retrieval",
            "post": "Cross-Encoder Reranking",
            "gen": "Comprehensive Research Synthesis"
        }
    )


    # --- Strategy 5: WEB SEARCH FLOW (Real-time Intelligence) ---
    web_flow = make_rag_flow(
        name="web_rag",
        pre_retrieval_fn=lambda q: {"candidates": [
            {"text": q, "weight": 1.0, "type": "web"},
            {"text": q, "weight": 0.8, "type": "original"} 
        ]},
        retrieval_fn=lambda pre_out, chat_id, alpha, k, t_key: retr.retrieve(pre_out, k=k, chat_id=chat_id, alpha=alpha, tavily_api_key=t_key),
        post_retrieval_fn=lambda hits, q, threshold: post.process(hits, q, final_k=10, compress=False, threshold=0.0, skip_selection=True),
        generation_fn=lambda q, ctx, hist: gen_pipe.run(q, ctx, hist, instructions=(
            "Synthesize an answer using both the provided internal documents and real-time web search results. "
            "If the user asks for news or recent events, treat results from the last 24-48 hours as highly relevant even if they don't exactly match 'today'. "
            "Always prioritize web information for queries requiring timeliness, and reference internal context only if it adds depth."
        )),
        trace_labels={
            "pre": "Web Search Query Optimization",
            "retr": "Real-time Intelligence Retrieval",
            "post": "Source Validation & Trust Scoring",
            "gen": "Web-Augmented Synthesis"
        }
    )

    # --- Strategy Map ---
    flows = {
        "default_rag": rag_flow,
        "fast_rag": fast_flow,
        "graph_rag": graph_flow,
        "research_rag": research_flow,
        "web_rag": web_flow,
    }
    
    # Initialize Routing and Verification Logic
    router = Router(flow_scores={f: 1.0 for f in flows}, llm=llm)
    judge = Judge(confidence_threshold=0.6)
    fusion = FusionEngine()

    _orchestrator_instance = Orchestrator(
        flows=flows,
        router=router,
        judge=judge,
        fusion_engine=fusion,
    )
    
    return _orchestrator_instance
