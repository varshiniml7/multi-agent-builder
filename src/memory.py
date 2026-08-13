"""
Vector-database memory layer (ChromaDB).

Every agent's output is written here as a document, tagged with metadata
(which agent produced it, which step it was, the task it answered). Before
an agent runs, it queries this store for the most semantically relevant
prior context instead of being handed the entire raw transcript -- this is
what keeps prompts small and decisions grounded as the workflow grows to
many steps and agents.
"""
import uuid
import time
from typing import Optional

import chromadb
from .config import config


class SharedMemory:
    def __init__(self, session_id: str, persist_dir: Optional[str] = None, embedding_function=None):
        """
        embedding_function: optional override for ChromaDB's embedding function.
        Defaults to Chroma's built-in all-MiniLM-L6-v2 (downloaded on first use).
        Swap this in production for e.g. a hosted embedding API, or in tests for
        a fast deterministic stub so no network call / model download is needed.
        """
        self.session_id = session_id
        self.client = chromadb.PersistentClient(path=persist_dir or config.chroma_persist_dir)
        kwargs = {"embedding_function": embedding_function} if embedding_function else {}
        # One collection per run so sessions never bleed into each other.
        self.collection = self.client.get_or_create_collection(
            name=f"session_{session_id}",
            metadata={"hnsw:space": "cosine"},
            **kwargs,
        )

    def write(self, text: str, agent_name: str, step: int, tag: str = "output") -> str:
        """Store a piece of agent output/context and return its doc id."""
        doc_id = str(uuid.uuid4())
        self.collection.add(
            ids=[doc_id],
            documents=[text],
            metadatas=[{
                "agent": agent_name,
                "step": step,
                "tag": tag,
                "ts": time.time(),
            }],
        )
        return doc_id

    def query(self, query_text: str, k: int = 4, exclude_agent: Optional[str] = None) -> list[dict]:
        """Return the k most relevant memory entries for a query."""
        if self.collection.count() == 0:
            return []
        where = {"agent": {"$ne": exclude_agent}} if exclude_agent else None
        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(k, self.collection.count()),
            where=where,
        )
        out = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for doc, meta in zip(docs, metas):
            out.append({"text": doc, "agent": meta.get("agent"), "step": meta.get("step")})
        return out

    def all_outputs(self) -> list[dict]:
        """Everything written this session, in insertion order (for the final report)."""
        data = self.collection.get()
        items = list(zip(data["ids"], data["documents"], data["metadatas"]))
        items.sort(key=lambda x: x[2].get("step", 0))
        return [{"agent": m.get("agent"), "step": m.get("step"), "text": d} for _, d, m in items]

    def reset(self):
        self.client.delete_collection(f"session_{self.session_id}")
