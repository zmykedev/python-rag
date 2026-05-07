# Manages a persistent ChromaDB collection for storing and retrieving document embeddings.

import chromadb
from chromadb.config import Settings

_COLLECTION_NAME = "rag_documents"
_client: chromadb.ClientAPI | None = None


def _get_client(persist_directory: str = "./chroma_db") -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client, creating it once per process."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _get_collection(persist_directory: str = "./chroma_db") -> chromadb.Collection:
    """Return (or create) the RAG document collection."""
    client = _get_client(persist_directory)
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    chunks: list[dict],
    embeddings: list[list[float]],
    persist_directory: str = "./chroma_db",
) -> None:
    """Store text chunks and their embeddings in ChromaDB.

    Args:
        chunks: List of chunk dicts with 'text', 'source', and 'chunk_index' keys.
        embeddings: Corresponding list of embedding vectors.
        persist_directory: Path where the ChromaDB data files are stored.
    """
    collection = _get_collection(persist_directory)

    ids = [f"{chunk['source']}__chunk_{chunk['chunk_index']}" for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [{"source": chunk["source"], "chunk_index": chunk["chunk_index"]} for chunk in chunks]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def query(
    query_embedding: list[float],
    top_k: int = 5,
    persist_directory: str = "./chroma_db",
) -> list[dict]:
    """Retrieve the most relevant chunks for a query embedding.

    Args:
        query_embedding: The embedding vector for the user's question.
        top_k: Number of top results to return.
        persist_directory: Path where the ChromaDB data files are stored.

    Returns:
        A list of dicts with 'text', 'source', 'chunk_index', and 'distance' keys.
    """
    collection = _get_collection(persist_directory)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "text": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "distance": dist,
            }
        )

    return chunks
