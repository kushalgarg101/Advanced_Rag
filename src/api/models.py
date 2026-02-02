"""
Database Models

Defines the SQLAlchemy ORM models including Chat sessions, Message history with RAG metadata, and uploaded Documents.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from .database import Base

class Chat(Base):
    """
    Represents a unique conversation session.
    
    Attributes:
        id (int): Primary key.
        title (str): The user-facing title of the chat.
        created_at (datetime): Timestamp of creation.
        messages (list): Relationship to associated Message records.
        documents (list): Relationship to associated Document records.
    """
    __tablename__ = "chats"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    
    messages = relationship("Message", back_populates="chat", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="chat", cascade="all, delete-orphan")

class Message(Base):
    """
    Represents a specific role-based message within a Chat session.
    
    Includes extensive metadata for RAG explainability and verification.
    
    Attributes:
        id (int): Primary key.
        chat_id (int): Foreign key to the parent Chat.
        role (str): The sender's role (user, assistant).
        content (str): The raw text content of the message.
        sources (json): A list of retrieval context chunks used for the response.
        process_steps (json): A trace of the RAG pipeline steps executed.
        verification_report (json): Detailed fact-checking results for the message.
        created_at (datetime): Timestamp of creation.
    """
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    chat_id = Column(Integer, ForeignKey("chats.id"))
    role = Column(String)  # "user" or "assistant"
    content = Column(Text)
    
    # Structure: List[Dict] with keys: text, metadata, etc.
    sources = Column(JSON, default=list) 
    
    # Structure: List[Dict] with keys: step_name, description, status, etc.
    process_steps = Column(JSON, default=list) 
    
    # Store detailed fact-checking/verification results
    verification_report = Column(JSON, default=dict)

    created_at = Column(DateTime, default=datetime.utcnow)

    chat = relationship("Chat", back_populates="messages")

class Document(Base):
    """
    Represents an uploaded and indexed source document.
    
    Attributes:
        id (int): Primary key.
        chat_id (int): Parent chat session the document belongs to.
        filename (str): The original name of the file.
        source_type (str): Format of the file (e.g., pdf, txt).
        chunk_count (int): Number of vector chunks generated from the file.
        created_at (datetime): Timestamp of ingestion.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    chat_id = Column(Integer, ForeignKey("chats.id"))
    filename = Column(String)
    source_type = Column(String) 
    chunk_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    chat = relationship("Chat", back_populates="documents")
