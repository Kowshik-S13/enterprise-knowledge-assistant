"""Load documents from disk and split them into retrievable chunks.

Markdown is split on headings first so each chunk knows which section it came from
(better citations and better retrieval), then long sections are split recursively with
overlap so no fact is cut in half at a chunk boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from atlas.observability import get_logger

log = get_logger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    source: str  # path relative to the docs root
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


def load_documents(root: Path) -> list[Document]:
    if not root.exists():
        log.warning("docs_dir_missing", path=str(root))
        return []
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            text = _read_pdf(path) if path.suffix.lower() == ".pdf" else path.read_text("utf-8")
        except Exception as exc:  # one bad file must not take the service down
            log.warning("doc_load_failed", path=rel, error=str(exc))
            continue
        if text.strip():
            docs.append(Document(source=rel, text=text))
    log.info("docs_loaded", count=len(docs), root=str(root))
    return docs


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join(
        f"[page {i}]\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages, 1)
    )


@dataclass(frozen=True)
class RawChunk:
    source: str
    section: str
    text: str


def chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[RawChunk]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[RawChunk] = []
    for doc in docs:
        is_markdown = doc.source.lower().endswith((".md", ".markdown"))
        sections = header_splitter.split_text(doc.text) if is_markdown else None
        if sections:
            for section in sections:
                title = " > ".join(
                    section.metadata[k] for k in ("h1", "h2", "h3") if k in section.metadata
                )
                for piece in text_splitter.split_text(section.page_content):
                    chunks.append(RawChunk(doc.source, title, piece))
        else:
            for piece in text_splitter.split_text(doc.text):
                chunks.append(RawChunk(doc.source, "", piece))
    return chunks
