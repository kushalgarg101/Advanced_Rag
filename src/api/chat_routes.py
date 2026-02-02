"""
Chat API Routes

This module defines the RESTful endpoints for managing chat sessions,
uploading and indexing documents, and streaming RAG-augmented responses.
Fully asynchronous streaming to ensure the FastAPI event loop
remains responsive during long-running LLM generation.
"""

import json
import asyncio
import os
import shutil
from pathlib import Path
from typing import List, Generator, Any

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from . import models, schemas, deps
from .database import get_db
from .deps import get_orchestrator
from src.orchestrator import Orchestrator
from src.indexer.indexer import arun_indexing_pipeline, IndexingConfig, HierarchicalIndexer
from settings import settings
from src.logger import logger

# Initialize modular router
router = APIRouter(prefix="/chats", tags=["chats"])

@router.post("", response_model=schemas.Chat)
def create_chat(chat_in: schemas.ChatCreate, db: Session = Depends(get_db)):
    """
    Creates a new chat session.
    """
    chat = models.Chat(title=chat_in.title)
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return chat

@router.get("", response_model=List[schemas.Chat])
def list_chats(skip: int = 0, limit: int = 20, db: Session = Depends(get_db)):
    """
    Lists recent chat sessions with pagination.
    """
    return db.query(models.Chat).order_by(models.Chat.created_at.desc()).offset(skip).limit(limit).all()

@router.get("/{chat_id}", response_model=schemas.Chat)
def get_chat(chat_id: int, db: Session = Depends(get_db)):
    """
    Retrieves a specific chat session by ID, including its message history.
    """
    chat = db.query(models.Chat).filter(models.Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat

@router.post("/{chat_id}/documents")
async def upload_documents(
    chat_id: int,
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db)
):
    """
    Bulk uploads and indexes documents into the chat context.
    
    This endpoint:
    1. Saves the raw files to the designated data folder.
    2. Runs the hierarchical indexing pipeline (Async).
    3. Records the document metadata in the database.
    4. Resets the orchestrator to ensure the new context is immediately available.
    """
    chat = db.query(models.Chat).filter(models.Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    data_dir = Path(settings.DATA_FOLDER_PATH)
    if not data_dir.exists():
         data_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    saved_docs = []
    
    try:
        for file in files:
            file_path = data_dir / file.filename
            file.file.seek(0)
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_paths.append(str(file_path))
            
            doc = models.Document(
                chat_id=chat_id,
                filename=file.filename,
                source_type=file.content_type or "unknown",
                chunk_count=0 
            )
            saved_docs.append(doc)

        # Run hierarchical indexing (Vector Store + Knowledge Graph)
        await arun_indexing_pipeline(saved_paths, chat_id=chat_id)
        
        for doc in saved_docs:
            db.add(doc)
        
        db.commit()
        for doc in saved_docs:
            db.refresh(doc)
        
        # Invalidate cache to force reload of new index
        deps.reset_orchestrator()
        
        return {"message": f"{len(files)} files ingested successfully", "documents": saved_docs}
    except Exception as e:
        logger.error(f"Bulk ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for file in files:
            file.file.close()

@router.get("/{chat_id}/documents")
def list_documents(chat_id: int, db: Session = Depends(get_db)):
    """
    Lists all documents indexed for a specific chat.
    """
    return db.query(models.Document).filter(models.Document.chat_id == chat_id).all()

@router.delete("/{chat_id}/documents/{doc_id}")
def delete_document(chat_id: int, doc_id: int, db: Session = Depends(get_db)):
    """
    Deletes a document from both the database and the vector index.
    """
    doc = db.query(models.Document).filter(models.Document.id == doc_id, models.Document.chat_id == chat_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        config = IndexingConfig()
        hierarchy = HierarchicalIndexer(config)
        hierarchy.remove_source(doc.filename, chat_id=chat_id) 
        
        db.delete(doc)
        db.commit()
        
        return {"message": "Document deleted"}
    except Exception as e:
        logger.error(f"Deletion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/{chat_id}/message")
def send_message(
    chat_id: int,
    request: schemas.ChatRequest,
    db: Session = Depends(get_db),
    orchestrator: Orchestrator = Depends(get_orchestrator)
):
    """
    Main RAG interaction endpoint. Streams the response using SSE.
    
    Workflow:
    1. Persists the user query to the database immediately.
    2. Spawns an asynchronous task to run the RAG pipeline.
    3. Forwards pipeline status, citations, and content to the client via a StreamingResponse.
    4. Persists the final assistant response and verification report upon completion.
    """
    chat = db.query(models.Chat).filter(models.Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    # 1. Persist User Message
    user_msg = models.Message(chat_id=chat_id, role="user", content=request.query)
    db.add(user_msg)
    db.commit()

    # Shared state for persistence after stream
    collected_steps = []
    collected_sources = []
    
    async def event_stream():
        """
        Asynchronous generator for Server-Sent Events (SSE).
        """
        # Helper to format SSE
        def sse_format(data: dict) -> str:
            return f"data: {json.dumps(data)}\n\n"

        final_answer_container = {"text": ""}
        q = asyncio.Queue()
        loop = asyncio.get_event_loop()
        
        def threaded_callback(event_type: str, data: Any):
            """Bridge between synchronous orchestrator and async queue."""
            loop.call_soon_threadsafe(q.put_nowait, {"type": event_type, "content": data})

        async def run_orchestrator():
            """Worker task that executes the RAG pipeline in a background thread."""
            try:
                # Orchestrator runs in a thread to keep the loop free
                res = await asyncio.to_thread(
                    orchestrator.run,
                    request.query, 
                    history=request.history, 
                    chat_id=chat_id, 
                    strategy=request.strategy, 
                    callback=threaded_callback,
                    alpha=request.alpha,
                    top_k=request.top_k,
                    rerank_threshold=request.rerank_threshold,
                    tavily_api_key=getattr(request, "tavily_api_key", None)
                )
                await q.put({"type": "answer", "content": res["answer"]})
                await q.put({"type": "verification", "content": {
                    "verified": res["verified"],
                    "report": res["verification_report"]
                }})
            except Exception as e:
                logger.error(f"Orchestrator error: {e}")
                await q.put({"type": "error", "content": str(e)})
            finally:
                # Signal the end of the stream
                await q.put(None)

        bg_task = asyncio.create_task(run_orchestrator())
        collected_verification = {}
        
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                
                # Yield data based on internal RAG events
                if item["type"] == "answer":
                    final_answer_container["text"] = item["content"]
                elif item["type"] == "verification":
                    collected_verification = item["content"]
                elif item["type"] == "status":
                    collected_steps.append({"step": item["content"]})
                elif item["type"] == "sources":
                    nonlocal collected_sources
                    collected_sources = item["content"]
                
                yield sse_format(item)
                
        except asyncio.CancelledError:
            logger.info("SSE Stream cancelled by client")
            bg_task.cancel()
            try:
                await bg_task 
            except asyncio.CancelledError:
                pass
            raise
        finally:
            if not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except asyncio.CancelledError:
                    pass

        # 2. Persist Assistant Response and Verification Metadata
        try:
            if final_answer_container["text"]:
                asst_msg = models.Message(
                    chat_id=chat_id,
                    role="assistant",
                    content=final_answer_container["text"],
                    sources=collected_sources,
                    process_steps=collected_steps,
                    verification_report=collected_verification.get("report", {})
                )
                db.add(asst_msg)
                db.commit()
        except Exception as e:
            logger.error(f"Failed to save assistant history: {e}")

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@router.put("/{chat_id}", response_model=schemas.Chat)
def update_chat(chat_id: int, chat_in: schemas.ChatUpdate, db: Session = Depends(get_db)):
    """
    Updates a chat session (e.g., renaming the title).
    """
    chat = db.query(models.Chat).filter(models.Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    chat.title = chat_in.title
    db.commit()
    db.refresh(chat)
    return chat

@router.delete("/{chat_id}")
def delete_chat(chat_id: int, db: Session = Depends(get_db)):
    """
    Deletes a chat session and all its associated messages and documents.
    """
    chat = db.query(models.Chat).filter(models.Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    db.delete(chat)
    db.commit()
    return {"message": "Chat deleted"}

