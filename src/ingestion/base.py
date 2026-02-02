"""
provides the abstract base class for all document loaders.
All loaders must inherit from `BaseLoader` and implement the `load` method.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from .errors import FileReadError


class BaseLoader(ABC):
    """
    Abstract base class for document loaders.

    All document loaders must inherit from this class and implement
    the `load` method.

    """

    @abstractmethod
    async def load(self, path: str) -> list[dict]:
        """
        Load a file and return a list of document dictionaries.

        Args:
            path: Path to the file to load.

        Returns:
            List of document dicts with the following structure:
            [
                {
                    "text": str,       # Extracted text content
                    "source": str,     # File path or identifier
                    "metadata": dict   # e.g. {"page": 1, "author": ...}
                },
                ...
            ]

        Raises:
            FileReadError: If the file cannot be read.
            EmptyDocumentError: If no content is extractable.
        """
        pass

    def _validate_path(self, path: str) -> None:
        """
        Validate that the path exists and is a file.

        Args:
            path: Path to validate.

        Raises:
            FileReadError: If path doesn't exist or isn't a file.
        """
        p = Path(path)
        if not p.exists():
            raise FileReadError(f"File does not exist: {path}")
        if not p.is_file():
            raise FileReadError(f"Path is not a file: {path}")