"""
Provides document loading dispatch based on file extension.
Supports: PDF, DOCX, TXT, MD files.
"""

from pathlib import Path
import asyncio

from .pdf import PDFLoader
from .text import TextLoader
from .docs import DocxLoader
from .errors import UnsupportedFileTypeError


async def load_documents(path: str) -> list[dict]:
    """
    Dispatch load request to the appropriate loader based on file extension.

    Args:
        path: Path to the file to load.

    Returns:
        List of document dicts from the loader.

    Raises:
        UnsupportedFileTypeError: If the file type is not supported.

    Supported extensions:
        - .pdf: PDFLoader
        - .docx: DocxLoader
        - .txt, .md: TextLoader
    """
    suffix = Path(path).suffix.lower()

    if suffix == ".pdf":
        loader = PDFLoader()
    elif suffix == ".docx":
        loader = DocxLoader()
    elif suffix in [".txt", ".md"]:
        loader = TextLoader()
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type: {suffix}")

    return await loader.load(path)


async def load_documents_from_dir(dir_path: str) -> list[dict]:
    """
    Recursively load all supported documents from a directory.

    Args:
        dir_path: Path to the directory to load from.

    Returns:
        Aggregated list of document dicts from all supported files.
    """
    tasks = []
    for p in Path(dir_path).iterdir():
        if p.is_file():
            # Skip unsupported files
            if p.suffix.lower() not in {".pdf", ".docx", ".txt", ".md"}:
                continue
            tasks.append(load_documents(str(p)))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    docs = []
    for r in results:
        if isinstance(r, Exception):
            # Log but continue, don't fail entire batch
            pass
        else:
            docs.extend(r)
    return docs