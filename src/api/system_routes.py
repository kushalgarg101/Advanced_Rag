"""
endpoints for global system configuration management,
such as persisting API keys and runtime parameters to the environment.
"""

from fastapi import APIRouter, HTTPException
from . import schemas, deps
from settings import settings
import os
from pathlib import Path
from src.logger import logger

# Initialize system router
router = APIRouter(prefix="/system", tags=["system"])

def update_env_variable(key: str, value: str):
    """
    Persists a configuration key-value pair to the .env file.
    
    Ensures that runtime settings survive application restarts.
    """
    env_path = Path(".env")
    if not env_path.exists():
        with open(env_path, "w") as f:
            f.write(f"{key}={value}\n")
        return

    lines = env_path.read_text().splitlines()
    found = False
    new_lines = []
    for line in lines:
        if line.startswith(f"{key}="):
            new_lines.append(f"{key}={value}")
            found = True
        else:
            new_lines.append(line)
    
    if not found:
        new_lines.append(f"{key}={value}")
    
    env_path.write_text("\n".join(new_lines) + "\n")

@router.post("/settings")
async def update_settings(settings_in: schemas.SystemSettings):
    """
    Updates and persists global system settings.
    
    If the Tavily API key is provided, it is saved to .env and the
    Orchestrator singleton is reset to apply the new credentials.
    """
    try:
        if settings_in.tavily_api_key is not None:
            update_env_variable("TAVILY_API_KEY", settings_in.tavily_api_key)
            
            # Update runtime singleton
            settings.TAVILY_API_KEY = settings_in.tavily_api_key
            
            # Reset orchestrator to force re-initialization with new key
            deps.reset_orchestrator()
            logger.info(f"System settings updated. Tavily key persisted to .env")
        
        return {"status": "success", "message": "Settings updated and persisted"}
    except Exception as e:
        logger.error(f"Failed to update system settings: {e}")
        raise HTTPException(status_code=500, detail=str(e))
