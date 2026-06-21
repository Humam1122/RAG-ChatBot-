"""Utility script for creating a persistent Chroma vector database from a PDF.

RAG pipeline covered here:
1. Loading   -> Read PDF pages with PyPDFLoader.
2. Splitting -> Chunk documents with RecursiveCharacterTextSplitter.
3. Embedding -> Convert chunks into vectors using OpenAI or Mistral embeddings.
4. Storage   -> Persist vectors and chunk metadata in ChromaDB.

You can run this script directly:
    python create_database.py --pdf path/to/document.pdf

Or import `index_pdf` from app.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_openai import OpenAIEmbeddings

EmbeddingProvider = Literal["openai", "mistral", "local"]

DEFAULT_CHROMA_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "pdf_rag_collection"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


# Load environment variables from .env as soon as this module is imported.
load_dotenv()


def _validate_api_key(provider: EmbeddingProvider) -> None:
    """Fail early with a useful message if the required API key is missing."""
    if provider == "local":
        return
    key_name = "OPENAI_API_KEY" if provider == "openai" else "MISTRAL_API_KEY"
    key_value = os.getenv(key_name)
    if not key_value or key_value == "your_api_key_here":
        raise RuntimeError(
            f"Missing {key_name}. Add it to your .env file before indexing documents."
        )


def get_embeddings(provider: EmbeddingProvider = "openai"):
    """Create the embedding model used to vectorize document chunks.

    OpenAI is the default because `text-embedding-3-small` is inexpensive and strong.
    Mistral is included as an option because the project template includes MISTRAL_API_KEY.
    Local uses Chroma's built-in keyless local embedding function.
    """
    if provider == "local":
        return None
        
    _validate_api_key(provider)

    if provider == "mistral":
        return MistralAIEmbeddings(model="mistral-embed")

    return OpenAIEmbeddings(model="text-embedding-3-small")


def load_pdf(pdf_path: str | Path) -> list[Document]:
    """Loading: ingest a PDF file using LangChain's PyPDFLoader."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    if not documents:
        raise ValueError("No pages could be loaded from this PDF.")

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Splitting: break PDF pages into overlapping, retrieval-friendly chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the PDF.")

    return chunks


def create_vector_store(
    chunks: list[Document],
    persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_provider: EmbeddingProvider = "openai",
    reset: bool = True,
) -> Chroma:
    """Embedding + Storage: create and persist a Chroma vector store.

    If reset=True, the existing Chroma directory is removed before re-indexing. This is
    convenient for a single-document chatbot. For multi-document production systems,
    use separate collection names, document IDs, or metadata filters instead.
    """
    persist_directory = Path(persist_directory)

    if reset and persist_directory.exists():
        try:
            shutil.rmtree(persist_directory)
        except PermissionError:
            # Fallback: if the directory is locked because the database is open (e.g. by Streamlit),
            # delete the collection via the client API rather than deleting the directory files.
            import chromadb
            try:
                client = chromadb.PersistentClient(path=str(persist_directory))
                client.delete_collection(collection_name)
            except Exception:
                pass

    embeddings = get_embeddings(embedding_provider)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),
        collection_name=collection_name,
    )

    # Chroma persists automatically in newer versions.
    return vector_store


def index_pdf(
    pdf_path: str | Path,
    persist_directory: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_provider: EmbeddingProvider = "openai",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    reset: bool = True,
) -> dict[str, int | str]:
    """End-to-end indexing pipeline: Loading -> Splitting -> Embedding -> Storage."""
    documents = load_pdf(pdf_path)
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    create_vector_store(
        chunks,
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_provider=embedding_provider,
        reset=reset,
    )

    result = {
        "pdf_path": str(pdf_path),
        "pages_loaded": len(documents),
        "chunks_created": len(chunks),
        "persist_directory": str(persist_directory),
        "collection_name": collection_name,
        "embedding_provider": embedding_provider,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }

    # Store lightweight metadata beside the Chroma files so the Streamlit app knows
    # which embedding provider/dimensions were used when it reloads an existing index.
    metadata_path = Path(persist_directory) / "index_metadata.json"
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a PDF into a persistent ChromaDB store.")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file to index.")
    parser.add_argument(
        "--persist-directory",
        default=DEFAULT_CHROMA_DIR,
        help=f"Where to store ChromaDB files. Default: {DEFAULT_CHROMA_DIR}",
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help=f"Chroma collection name. Default: {DEFAULT_COLLECTION_NAME}",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=["openai", "mistral", "local"],
        default="local",
        help="Embedding provider to use. Default: local",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Append to the existing Chroma collection instead of resetting it.",
    )

    args = parser.parse_args()
    result = index_pdf(
        pdf_path=args.pdf,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_provider=args.embedding_provider,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=not args.no_reset,
    )

    print("Indexing complete:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
