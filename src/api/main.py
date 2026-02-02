"""
API Entry Point

initializes the FastAPI application, configures middleware,
handles the application lifespan (database initialization), and includes
the modular API routers.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import asyncio
from .database import engine, Base
from . import chat_routes, system_routes
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the application lifecycle.
    
    Performs startup tasks like database table creation and ensures
    graceful handling of shutdown signals to prevent noisy tracebacks.
    """
    # Initialize database schema on startup
    Base.metadata.create_all(bind=engine)
    try:
        yield
    except asyncio.CancelledError:
        # Suppress cancellation error during uvicorn reload/shutdown
        pass

# Initialize FastAPI with advanced lifespan management
app = FastAPI(
    title="Lego RAG API",
    description="A modular RAG (Retrieval-Augmented Generation) system with Knowledge Graph and Multi-Strategy support.",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register modular API routers
app.include_router(chat_routes.router)
app.include_router(system_routes.router)

@app.get("/")
async def read_root():
    """
    Root health check endpoint.
    """
    return {
        "status": "online",
        "service": "Lego RAG API",
        "version": "1.0.0"
    }
