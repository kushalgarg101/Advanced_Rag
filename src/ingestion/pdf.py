"""
Loader for PDF files using pypdf library.
"""

from pypdf import PdfReader
from pathlib import Path
import asyncio

from .base import BaseLoader
from .errors import EmptyDocumentError


class PDFLoader(BaseLoader):
    """
    Loader for PDF files using pypdf.

    Extracts text content from each page and returns them as separate
    document chunks with page metadata.
    """

    async def load(self, path: str) -> list[dict]:
        """
        Load a PDF file and extract text from all pages.

        Args:
            path: Path to the PDF file.

        Returns:
            List of document dicts, one per page with extractable text.

        Raises:
            FileReadError: If the file cannot be read.
            EmptyDocumentError: If no text can be extracted from the PDF.
        """
        self._validate_path(path)

        def _read_pdf():
            reader = PdfReader(path)
            docs = []
            for i, page in enumerate(reader.pages):
                try:
                    text = page.extract_text()
                except Exception:
                    continue
                if text and text.strip():
                    docs.append({
                        "text": text,
                        "source": Path(path).name,
                        "metadata": {"page": i, "filetype": "pdf"},
                    })
            return docs

        docs = await asyncio.to_thread(_read_pdf)

        if not docs:
            raise EmptyDocumentError(f"No extractable text in PDF: {path}")

        return docs