"""

defines the data validation and serialization schemas for the 
FastAPI application, ensuring consistent data structures for API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

# --- Message Schemas ---

class MessageBase(BaseModel):
    """Base schema for Chat Messages."""
    role: str = Field(..., description="The role of the message sender ('user' or 'assistant')")
    content: str = Field(..., description="The text content of the message")
    sources: Optional[List[Dict[str, Any]]] = Field(default=[], description="Citations used for the response")
    process_steps: Optional[List[Dict[str, Any]]] = Field(default=[], description="Internal trace of RAG pipeline steps")
    verification_report: Optional[Dict[str, Any]] = Field(default={}, description="Fact-checking results")

class MessageCreate(MessageBase):
    """Schema for creating a new Message."""
    pass

class Message(MessageBase):
    """Full Message representation with metadata."""
    id: int
    chat_id: int
    created_at: datetime

    class Config:
        from_attributes = True

# --- Chat Schemas ---

class ChatBase(BaseModel):
    """Base schema for Chat sessions."""
    title: Optional[str] = Field(default="New Chat", description="Human-readable title for the chat")

class ChatCreate(ChatBase):
    """Schema for creating a new Chat."""
    pass

class ChatUpdate(BaseModel):
    """Schema for updating Chat metadata."""
    title: str

class Chat(ChatBase):
    """Full Chat representation including message history."""
    id: int
    created_at: datetime
    messages: List[Message] = []

    class Config:
        from_attributes = True

# --- Request/Response specific schemas ---

class ChatRequest(BaseModel):
    """
    Schema for a user's chat query request.
    
    Includes RAG pipeline configuration parameters.
    """
    query: str = Field(..., description="The user's question or search query")
    history: Optional[List[Dict[str, str]]] = Field(default=[], description="Previous conversation context")
    strategy: Optional[str] = Field(default="auto", description="RAG strategy (auto, parallel, research, etc.)")
    alpha: Optional[float] = Field(default=0.6, description="Hybrid search alpha (0=sparse, 1=dense)")
    top_k: Optional[int] = Field(default=10, description="Number of results to retrieve")
    rerank_threshold: Optional[float] = Field(default=0.5, description="Minimum score for reranked results")
    tavily_api_key: Optional[str] = Field(default=None, description="Optional Tavily API key for web search")

class SystemSettings(BaseModel):
    """Schema for updating global system configuration."""
    tavily_api_key: Optional[str] = None
    alpha: Optional[float] = 0.6
    top_k: Optional[int] = 10
    rerank_threshold: Optional[float] = 0.5
