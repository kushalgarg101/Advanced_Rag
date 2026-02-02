"""

Centralized configuration
Loads environment variables from .env file.

"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All paths should be specified as absolute paths in the .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # Data Paths
    DATA_FOLDER_PATH: str = Field(
        default=...,
        description="Absolute path to folder containing documents (PDF, TXT, DOCX, etc.)"
    )
    EMBEDDING_MODEL_PATH: str = Field(
        default=...,
        description="Absolute path to local embedding model folder"
    )
    VECTOR_DB_PATH: str = Field(
        default=...,
        description="Absolute path to ChromaDB persistence directory"
    )
    KNOWLEDGE_GRAPH_PATH: str = Field(
        default=...,
        description="Absolute path to knowledge graph .pkl file"
    )
    COLLECTION_NAME: str = Field(
        default=...,
        description="ChromaDB collection name"
    )
    DOCSTORE_PATH: str = Field(
        default=...,
        description="Absolute path to docstore JSON file"
    )

    # API Keys
    GROQ_API_KEY: str = Field(
        default="",
        description="API key for Groq LLM service"
    )
    TAVILY_API_KEY: str = Field(
        default="",
        description="Optional API key for Tavily search service"
    )


# Singleton settings instance
settings = Settings()