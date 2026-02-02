"""
Loader for .docx files.
"""

from docx import Document as DocxDocument
from pathlib import Path
import asyncio

from .base import BaseLoader
from .errors import EmptyDocumentError


class DocxLoader(BaseLoader):
    """
    Loader for .docx files.

    Extracts paragraph text and returns as a single document chunk.
    """

    async def load(self, path: str) -> list[dict]:
        """
        Load a DOCX file and extract text from all paragraphs.

        Args:
            path: Path to the DOCX file.

        Returns:
            List containing a single document dict with extracted text.

        Raises:
            FileReadError: If the file cannot be read.
            EmptyDocumentError: If no readable text is found.
        """
        self._validate_path(path)

        def _read_docx():
            doc = DocxDocument(path)
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            return text

        text = await asyncio.to_thread(_read_docx)

        if not text.strip():
            raise EmptyDocumentError(f"DOCX contains no readable text: {path}")

        return [{
            "text": text,
            "source": Path(path).name,
            "metadata": {"filetype": "docx"},
        }]