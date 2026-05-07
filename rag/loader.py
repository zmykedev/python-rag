# Loads and parses documents from PDF, DOCX, and TXT files into plain text strings.

import os
from pathlib import Path


def load_file(file_path: str) -> str:
    """Load a single document file and return its text content.

    Args:
        file_path: Absolute or relative path to a .pdf, .docx, or .txt file.

    Returns:
        The extracted plain text content of the file.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()

    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")

    if ext == ".pdf":
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        pages = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages)

    if ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs]
        return "\n".join(paragraphs)

    raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .docx, .txt")


def load_directory(dir_path: str) -> list[dict]:
    """Load all supported documents from a directory.

    Args:
        dir_path: Path to a directory containing documents.

    Returns:
        A list of dicts with keys 'text' (str) and 'source' (str filename).
    """
    supported = {".pdf", ".docx", ".txt"}
    directory = Path(dir_path)
    documents = []

    for file_path in sorted(directory.iterdir()):
        if file_path.suffix.lower() in supported:
            text = load_file(str(file_path))
            if text.strip():
                documents.append({"text": text, "source": file_path.name})

    return documents
