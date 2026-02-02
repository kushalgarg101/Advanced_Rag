"""

Unified Pydantic models for data flowing through all pipeline stages.
Provides type safety, validation, and serialization for the entire pipeline.

Pipeline Stages:
    1. Indexing: DocumentChunk, IndexedChunk
    2. Pre-Retrieval: QueryCandidate, PreRetrievalOutput
    3. Retrieval: RetrievedChunk, RetrievalOutput
    4. Post-Retrieval: ProcessedChunk, PostRetrievalOutput
    5. Generation: GenerationOutput
    6. Orchestration: PipelineContext (tracks all stages)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field, ConfigDict

class ChunkType(str, Enum):
    """Types of chunks in hierarchical indexing."""
    PARENT = "parent"
    CHILD = "child"


class QueryCandidateType(str, Enum):
    """Types of query candidates from pre-retrieval."""
    ORIGINAL = "original"
    EXPANDED = "expanded"
    HYDE = "hyde"
    SUBQUERY = "subquery"
    REWRITTEN = "rewritten"


class PipelineStage(str, Enum):
    """Stages in the RAG pipeline."""
    INDEXING = "indexing"
    PRE_RETRIEVAL = "pre_retrieval"
    RETRIEVAL = "retrieval"
    POST_RETRIEVAL = "post_retrieval"
    GENERATION = "generation"
    COMPLETE = "complete"
    ERROR = "error"


class DocumentMetadata(BaseModel):
    """Metadata attached to a document chunk."""
    model_config = ConfigDict(extra="allow")

    source: str = Field(default="", description="Source file or URL")
    page: Optional[int] = Field(default=None, description="Page number if applicable")
    filetype: Optional[str] = Field(default=None, description="File type (pdf, txt, etc.)")
    chunk_index: Optional[int] = Field(default=None, description="Index within parent document")
    parent_id: Optional[str] = Field(default=None, description="Parent chunk ID for hierarchical indexing")
    created_at: datetime = Field(default_factory=datetime.now)


class DocumentChunk(BaseModel):
    """A chunk of text from a document (pre-indexing)."""
    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str = Field(..., description="The text content of the chunk")
    metadata: DocumentMetadata = Field(default_factory=DocumentMetadata)
    chunk_type: ChunkType = Field(default=ChunkType.CHILD)


class IndexedChunk(DocumentChunk):
    """A chunk that has been indexed with embeddings."""
    embedding: Optional[List[float]] = Field(default=None, description="Vector embedding")
    summary: Optional[str] = Field(default=None, description="LLM-generated summary for parent chunks")


class QueryCandidate(BaseModel):
    """A query candidate generated during pre-retrieval."""
    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: str(uuid4()))
    original_query: str = Field(..., description="The original user query")
    text: str = Field(..., description="The candidate query text")
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="Relevance weight")
    candidate_type: QueryCandidateType = Field(default=QueryCandidateType.ORIGINAL)


class PreRetrievalOutput(BaseModel):
    """Output from the pre-retrieval stage."""
    model_config = ConfigDict(extra="allow")

    original_query: str = Field(..., description="The original user query")
    candidates: List[QueryCandidate] = Field(default_factory=list)
    hyde_text: Optional[str] = Field(default=None, description="HyDE hypothetical document")
    sql_query: Optional[str] = Field(default=None, description="Structured query if applicable")
    step_back_query: Optional[str] = Field(default=None, description="Step-back abstracted query")
    timestamp: datetime = Field(default_factory=datetime.now)


class RetrievedChunk(BaseModel):
    """A chunk retrieved from the vector store."""
    model_config = ConfigDict(extra="allow")

    chunk_id: str = Field(..., description="Chunk identifier from the index")
    text: str = Field(..., description="The chunk text content")
    score: float = Field(default=0.0, description="Relevance score (higher is better)")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    retrieval_method: str = Field(default="dense", description="dense, sparse, or hybrid")


class RetrievalOutput(BaseModel):
    """Output from the retrieval stage."""
    model_config = ConfigDict(extra="allow")

    chunks: List[RetrievedChunk] = Field(default_factory=list)
    query_used: str = Field(default="", description="The query that was used for retrieval")
    total_retrieved: int = Field(default=0)
    retrieval_method: str = Field(default="hybrid")
    timestamp: datetime = Field(default_factory=datetime.now)


class ProcessedChunk(BaseModel):
    """A chunk after post-retrieval processing (reranking, compression)."""
    model_config = ConfigDict(extra="allow")

    chunk_id: str = Field(..., description="Original chunk identifier")
    text: str = Field(..., description="Text content (possibly compressed)")
    original_text: Optional[str] = Field(default=None, description="Original text before compression")
    score: float = Field(default=0.0, description="Final relevance score after reranking")
    rerank_score: Optional[float] = Field(default=None, description="Score from reranking model")
    is_compressed: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PostRetrievalOutput(BaseModel):
    """Output from the post-retrieval stage."""
    model_config = ConfigDict(extra="allow")

    chunks: List[ProcessedChunk] = Field(default_factory=list)
    dropped_count: int = Field(default=0, description="Number of chunks filtered out")
    contradiction_detected: bool = Field(default=False)
    timestamp: datetime = Field(default_factory=datetime.now)


class VerificationReport(BaseModel):
    """Report from answer verification."""
    model_config = ConfigDict(extra="allow")

    verified: bool = Field(default=False)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    unsupported_claims: List[str] = Field(default_factory=list)
    supporting_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    method: str = Field(default="none", description="Verification method used")


class GenerationOutput(BaseModel):
    """Output from the generation stage."""
    model_config = ConfigDict(extra="allow")

    text: str = Field(default="", description="Generated answer text")
    contexts_used: List[ProcessedChunk] = Field(default_factory=list)
    verification: VerificationReport = Field(default_factory=VerificationReport)
    attempts: int = Field(default=1, description="Number of generation attempts")
    timestamp: datetime = Field(default_factory=datetime.now)


class PipelineContext(BaseModel):
    """
    Central context object that tracks data through all pipeline stages.

    This is the primary data structure for managing user input as it flows
    through the entire RAG pipeline. It maintains a complete trace of
    transformations and can be serialized for logging or debugging.

    """
    model_config = ConfigDict(extra="allow")

    # Identifiers
    id: str = Field(default_factory=lambda: str(uuid4()), description="Unique pipeline run ID")
    query: str = Field(..., description="Original user query")

    # Stage tracking
    current_stage: PipelineStage = Field(default=PipelineStage.PRE_RETRIEVAL)
    started_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = Field(default=None)

    # Stage outputs (None until that stage completes)
    pre_retrieval: Optional[PreRetrievalOutput] = Field(default=None)
    retrieval: Optional[RetrievalOutput] = Field(default=None)
    post_retrieval: Optional[PostRetrievalOutput] = Field(default=None)
    generation: Optional[GenerationOutput] = Field(default=None)

    # Error tracking
    error: Optional[str] = Field(default=None)
    error_stage: Optional[PipelineStage] = Field(default=None)

    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def set_stage(self, stage: PipelineStage) -> None:
        """Update the current pipeline stage."""
        self.current_stage = stage
        if stage == PipelineStage.COMPLETE:
            self.completed_at = datetime.now()

    def set_error(self, error: str, stage: Optional[PipelineStage] = None) -> None:
        """Record an error."""
        self.error = error
        self.error_stage = stage or self.current_stage
        self.current_stage = PipelineStage.ERROR

    @property
    def is_complete(self) -> bool:
        """Check if pipeline has finished."""
        return self.current_stage in (PipelineStage.COMPLETE, PipelineStage.ERROR)

    @property
    def duration_ms(self) -> Optional[float]:
        """Get pipeline duration in milliseconds."""
        if self.completed_at:
            delta = self.completed_at - self.started_at
            return delta.total_seconds() * 1000
        return None

    def get_final_answer(self) -> str:
        """Get the final generated answer."""
        if self.generation:
            return self.generation.text
        return ""

    def get_sources(self) -> List[Dict[str, Any]]:
        """Get source citations from post-retrieval chunks."""
        if self.post_retrieval:
            return [
                {"chunk_id": c.chunk_id, "text": c.text[:200], "metadata": c.metadata}
                for c in self.post_retrieval.chunks
            ]
        return []

    def to_summary_dict(self) -> Dict[str, Any]:
        """Get a summary dict for logging/debugging."""
        return {
            "id": self.id,
            "query": self.query,
            "stage": self.current_stage.value,
            "has_error": self.error is not None,
            "candidates_count": len(self.pre_retrieval.candidates) if self.pre_retrieval else 0,
            "retrieved_count": len(self.retrieval.chunks) if self.retrieval else 0,
            "final_chunks": len(self.post_retrieval.chunks) if self.post_retrieval else 0,
            "answer_length": len(self.generation.text) if self.generation else 0,
            "duration_ms": self.duration_ms,
        }


def create_pipeline_context(query: str, **metadata) -> PipelineContext:
    """
    Create a new pipeline context for a user query.

    Args:
        query: The user's input query.
        **metadata: Additional metadata to attach.

    Returns:
        A new PipelineContext ready for pipeline execution.
    """
    return PipelineContext(query=query, metadata=metadata)


def chunk_to_retrieved(
    chunk_id: str,
    text: str,
    score: float,
    metadata: Optional[Dict] = None,
    method: str = "dense"
) -> RetrievedChunk:
    """Helper to create a RetrievedChunk from raw values."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata=metadata or {},
        retrieval_method=method,
    )


def retrieved_to_processed(
    chunk: RetrievedChunk,
    new_score: Optional[float] = None,
    compressed_text: Optional[str] = None,
) -> ProcessedChunk:
    """Convert a RetrievedChunk to a ProcessedChunk after post-processing."""
    return ProcessedChunk(
        chunk_id=chunk.chunk_id,
        text=compressed_text or chunk.text,
        original_text=chunk.text if compressed_text else None,
        score=new_score or chunk.score,
        is_compressed=compressed_text is not None,
        metadata=chunk.metadata,
    )
