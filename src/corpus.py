"""Check PDF text coverage using the same loader and splitter as ingestion."""

from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


@dataclass(frozen=True)
class Coverage:
    filename: str
    pages: int
    text_pages: int
    chunks: int


def load_corpus(
    data_dir, *, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP
):
    """Return indexable chunks and a row for every PDF, including empty scans."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = []
    coverage = []
    root = Path(data_dir)
    for path in sorted(root.rglob("*.pdf")):
        relative = path.relative_to(root)
        if any(part.startswith(".") or part == "chroma_db" for part in relative.parts):
            continue
        pages = PyPDFLoader(str(path)).load()
        parts = splitter.split_documents(pages)
        chunks.extend(parts)
        coverage.append(
            Coverage(
                str(relative),
                len(pages),
                sum(bool(p.page_content.strip()) for p in pages),
                len(parts),
            )
        )
    return chunks, coverage


def report(coverage):
    print(" Pages    Text  Chunks  File")
    for row in coverage:
        print(f"{row.pages:6}  {row.text_pages:6}  {row.chunks:6}  {row.filename}")
    usable = sum(row.chunks > 0 for row in coverage)
    print(
        f"{sum(r.pages for r in coverage):6}  {sum(r.text_pages for r in coverage):6}"
        f"  {sum(r.chunks for r in coverage):6}  {usable}/{len(coverage)} PDFs with chunks"
    )
    if usable < len(coverage):
        print("Warning: PDFs with zero chunks will be absent from retrieval.")


if __name__ == "__main__":
    # Use fixed defaults so the report is reproducible without a local .env file.
    _, rows = load_corpus(Path(__file__).resolve().parents[1] / "data")
    report(rows)
    if not any(row.chunks for row in rows):
        raise SystemExit("No text chunks found.")
