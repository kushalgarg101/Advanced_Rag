"""

Utility functions to convert between dict-based pipeline outputs and
typed Pydantic models.

"""

from typing import Dict, List, Any, Optional
from uuid import uuid4

from src.models import (
    # Pre-Retrieval
    QueryCandidate,
    QueryCandidateType,
    PreRetrievalOutput,
    # Retrieval
    RetrievedChunk,
    RetrievalOutput,
    # Post-Retrieval
    ProcessedChunk,
    PostRetrievalOutput,
    # Generation
    GenerationOutput,
    VerificationReport,
    # Context
    PipelineContext,
    PipelineStage,
)

def adapt_pre_retrieval(result: Dict[str, Any], query: str) -> PreRetrievalOutput:
    """
    Convert dict-based pre-retrieval output to typed PreRetrievalOutput.

    Args:
        result: Dict with 'candidates', 'hyde', 'sql' keys.
        query: The original user query.

    Returns:
        Typed PreRetrievalOutput model.
    """
    typed_candidates = []

    for c in result.get("candidates", []):
        ctype = QueryCandidateType.EXPANDED
        raw_type = c.get("type", "")
        if raw_type == "hyde":
            ctype = QueryCandidateType.HYDE
        elif raw_type == "subquery":
            ctype = QueryCandidateType.SUBQUERY
        elif raw_type == "rewritten":
            ctype = QueryCandidateType.REWRITTEN

        typed_candidates.append(QueryCandidate(
            id=c.get("id", str(uuid4())),
            original_query=c.get("original", query),
            text=c.get("text", ""),
            weight=c.get("weight", 1.0),
            candidate_type=ctype,
        ))

    return PreRetrievalOutput(
        original_query=query,
        candidates=typed_candidates,
        hyde_text=result.get("hyde"),
        sql_query=result.get("sql"),
    )


def adapt_retrieval(
    results: List[Dict[str, Any]],
    query: str,
    method: str = "hybrid"
) -> RetrievalOutput:
    """
    Convert list of retrieved chunk dicts to typed RetrievalOutput.

    Args:
        results: List of dicts with 'chunk_id', 'score', 'example_doc' keys.
        query: The query used for retrieval.
        method: Retrieval method (dense, sparse, hybrid).

    Returns:
        Typed RetrievalOutput model.
    """
    typed_chunks = []

    for r in results:
        doc = r.get("example_doc")
        text = ""
        metadata = {}

        if doc:
            text = getattr(doc, "page_content", "") or ""
            metadata = getattr(doc, "metadata", {}) or {}
        else:
            text = r.get("text", "")
            metadata = r.get("metadata", {})

        typed_chunks.append(RetrievedChunk(
            chunk_id=r.get("chunk_id", str(uuid4())),
            text=text,
            score=float(r.get("score", 0.0)),
            metadata=metadata,
            retrieval_method=method,
        ))

    return RetrievalOutput(
        chunks=typed_chunks,
        query_used=query,
        total_retrieved=len(typed_chunks),
        retrieval_method=method,
    )


def adapt_post_retrieval(results: List[Dict[str, Any]]) -> PostRetrievalOutput:
    """
    Convert list of processed chunk dicts to typed PostRetrievalOutput.

    Args:
        results: List of dicts with 'chunk_id', 'text', 'score', 'metadata' keys.

    Returns:
        Typed PostRetrievalOutput model.
    """
    typed_chunks = []

    for r in results:
        typed_chunks.append(ProcessedChunk(
            chunk_id=r.get("chunk_id", str(uuid4())),
            text=r.get("text", ""),
            score=float(r.get("score", 0.0)),
            metadata=r.get("metadata", {}),
            is_compressed=r.get("compressed", False),
        ))

    return PostRetrievalOutput(
        chunks=typed_chunks,
    )


def adapt_generation(result: Any, contexts: List[Dict]) -> GenerationOutput:
    """
    Convert generation result to typed GenerationOutput.

    Args:
        result: Generation result (dict or dataclass with text/verified attrs).
        contexts: List of context dicts used for generation.

    Returns:
        Typed GenerationOutput model.
    """
    # Handle dict
    if isinstance(result, dict):
        text = result.get("generated_text") or result.get("text", "")
        verified = bool(result.get("verified", False) or result.get("generated_verified", False))
        report = result.get("verification_report", {})
    else:
        # Handle dataclass/object
        text = getattr(result, "text", "") or getattr(result, "generated_text", "")
        verified = bool(getattr(result, "verified", False))
        report = getattr(result, "verification_report", {}) or {}

    # Convert contexts to ProcessedChunks
    typed_contexts = []
    for c in contexts:
        typed_contexts.append(ProcessedChunk(
            chunk_id=c.get("chunk_id", str(uuid4())),
            text=c.get("text", ""),
            score=float(c.get("score", 0.0)),
            metadata=c.get("metadata", {}),
        ))

    return GenerationOutput(
        text=text,
        contexts_used=typed_contexts,
        verification=VerificationReport(
            verified=verified,
            confidence_score=report.get("confidence", 0.0) if isinstance(report, dict) else 0.0,
        ),
    )


def create_context(query: str, **metadata) -> PipelineContext:
    """
    Create a new pipeline context for tracking a query through all stages.

    Args:
        query: The user's input query.
        **metadata: Additional metadata to attach.

    Returns:
        A new PipelineContext ready for pipeline execution.
    """
    return PipelineContext(query=query, metadata=metadata)


def update_context_with_pre_retrieval(
    ctx: PipelineContext,
    result: PreRetrievalOutput
) -> PipelineContext:
    """Update context with pre-retrieval results."""
    ctx.pre_retrieval = result
    ctx.set_stage(PipelineStage.RETRIEVAL)
    return ctx


def update_context_with_retrieval(
    ctx: PipelineContext,
    result: RetrievalOutput
) -> PipelineContext:
    """Update context with retrieval results."""
    ctx.retrieval = result
    ctx.set_stage(PipelineStage.POST_RETRIEVAL)
    return ctx


def update_context_with_post_retrieval(
    ctx: PipelineContext,
    result: PostRetrievalOutput
) -> PipelineContext:
    """Update context with post-retrieval results."""
    ctx.post_retrieval = result
    ctx.set_stage(PipelineStage.GENERATION)
    return ctx


def update_context_with_generation(
    ctx: PipelineContext,
    result: GenerationOutput
) -> PipelineContext:
    """Update context with generation results and mark as complete."""
    ctx.generation = result
    ctx.set_stage(PipelineStage.COMPLETE)
    return ctx
