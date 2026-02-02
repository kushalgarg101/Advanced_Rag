"""
Loader for .txt and .md files.
"""

from pathlib import Path
import asyncio

from .base import BaseLoader
from .errors import EmptyDocumentError


class TextLoader(BaseLoader):
    """
    Loader for .txt and .md files.

    Reads the entire file content as a single document chunk.
    """

    async def load(self, path: str) -> list[dict]:
        """
        Load a text or markdown file.

        Args:
            path: Path to the text file.

        Returns:
            List containing a single document dict with the file content.

        Raises:
            FileReadError: If the file cannot be read.
            EmptyDocumentError: If the file is empty.
        """
        self._validate_path(path)

        def _read():
            with open(path, "r", encoding="utf-8") as f:
                return f.read()

        text = await asyncio.to_thread(_read)

        if not text.strip():
            raise EmptyDocumentError(f"Empty text file: {path}")

        return [{
            "text": text,
            "source": Path(path).name,
            "metadata": {"filetype": Path(path).suffix.lstrip(".")},
        }]