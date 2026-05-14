"""
Tool-5: RAG Knowledge Base Tool
Retrieves relevant fault cases from TEP operational knowledge base.
Uses ChromaDB for vector similarity search.
Falls back to keyword search if ChromaDB is unavailable.
"""

import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import CHROMA_PERSIST_DIR, RAG_TOP_K, TEP_FAULT_DESCRIPTIONS

KB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "knowledge_base", "tep_fault_kb.json"
)


class RAGTool:
    """
    Retrieval-Augmented Generation tool for TEP fault knowledge.

    Primary: ChromaDB vector store with sentence embeddings.
    Fallback: TF-IDF keyword search (no GPU, no API key required).
    """

    def __init__(self, use_chroma: bool = True):
        self._use_chroma = use_chroma
        self._collection  = None
        self._cases: list[dict] = []
        self._tfidf_matrix = None
        self._vectorizer    = None
        self._loaded        = False

    def load(self) -> "RAGTool":
        """Load knowledge base and initialize retriever."""
        with open(KB_PATH, "r", encoding="utf-8") as f:
            kb = json.load(f)
        self._cases = kb["cases"]

        if self._use_chroma:
            try:
                self._init_chroma()
            except Exception as e:
                print(f"  [RAG] ChromaDB init failed ({e}), falling back to TF-IDF")
                self._use_chroma = False
                self._init_tfidf()
        else:
            self._init_tfidf()

        self._loaded = True
        print(f"  [RAG] Knowledge base loaded: {len(self._cases)} cases")
        return self

    def _init_chroma(self) -> None:
        import chromadb
        from chromadb.utils import embedding_functions

        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        # Use default embedding (all-MiniLM-L6-v2 via sentence-transformers if available,
        # else ChromaDB's built-in)
        try:
            ef = embedding_functions.DefaultEmbeddingFunction()
        except Exception:
            ef = None

        self._collection = client.get_or_create_collection(
            name="tep_fault_kb",
            embedding_function=ef,
        )

        # Populate if empty
        if self._collection.count() == 0:
            docs, ids, metas = [], [], []
            for case in self._cases:
                text = (
                    f"Fault {case['fault_id']}: {case['fault_label']}. "
                    f"{case['description']} "
                    f"Key variables: {', '.join(case['key_variables'])}. "
                    f"Response: {case['typical_response']}"
                )
                docs.append(text)
                ids.append(case["id"])
                metas.append({
                    "fault_id":    case["fault_id"],
                    "fault_label": case["fault_label"],
                    "severity":    case["severity"],
                })
            self._collection.add(documents=docs, ids=ids, metadatas=metas)
            print(f"  [RAG] Indexed {len(docs)} cases into ChromaDB")

    def _init_tfidf(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np

        self._texts = [
            f"Fault {c['fault_id']} {c['fault_label']} {c['description']} "
            f"{' '.join(c['key_variables'])} {c['typical_response']}"
            for c in self._cases
        ]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._vectorizer.fit_transform(self._texts)

    def save(self, path: str) -> None:
        """Save RAG tool state (cases + vectorizer) to disk."""
        import pickle
        state = {
            "cases":        self._cases,
            "use_chroma":   self._use_chroma,
            "texts":        getattr(self, "_texts", []),
            "vectorizer":   self._vectorizer,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    @staticmethod
    def load_from_file(path: str) -> "RAGTool":
        """Load a previously saved RAG tool from disk."""
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        tool = RAGTool(use_chroma=False)   # always use TF-IDF after save/load
        tool._cases      = state["cases"]
        tool._texts      = state.get("texts", [])
        tool._vectorizer = state.get("vectorizer")
        if tool._vectorizer is not None:
            tool._tfidf_matrix = tool._vectorizer.transform(tool._texts)
        tool._loaded = True
        return tool

    def retrieve(
        self,
        query: str,
        fault_id: Optional[int] = None,
        top_k: int = RAG_TOP_K
    ) -> dict:
        """
        Retrieve top-k relevant cases from the knowledge base.

        Parameters
        ----------
        query    : natural language query (e.g., "cooling water fault high temperature")
        fault_id : if provided, boost results for this fault class
        top_k    : number of cases to retrieve
        """
        assert self._loaded, "RAGTool must be loaded first"

        if self._use_chroma and self._collection is not None:
            results = self._retrieve_chroma(query, top_k)
        else:
            results = self._retrieve_tfidf(query, top_k)

        # If fault_id known, try to prepend exact match
        if fault_id is not None:
            exact = [c for c in self._cases if c["fault_id"] == fault_id]
            if exact and not any(r["fault_id"] == fault_id for r in results):
                results = exact[:1] + results[:top_k - 1]

        return {
            "tool": "rag",
            "query": query,
            "top_k": top_k,
            "rag_cases": results,   # KEY field for Evidence Schema
        }

    def _retrieve_chroma(self, query: str, top_k: int) -> list[dict]:
        res = self._collection.query(query_texts=[query], n_results=min(top_k, self._collection.count()))
        cases = []
        for i, (doc, meta) in enumerate(zip(
            res["documents"][0],
            res["metadatas"][0]
        )):
            cases.append({
                "fault_id":    meta["fault_id"],
                "fault_label": meta["fault_label"],
                "severity":    meta["severity"],
                "summary":     doc[:300] + "..." if len(doc) > 300 else doc,
                "rank":        i + 1,
            })
        return cases

    def _retrieve_tfidf(self, query: str, top_k: int) -> list[dict]:
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        q_vec = self._vectorizer.transform([query])
        sims  = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]

        return [
            {
                "fault_id":    self._cases[i]["fault_id"],
                "fault_label": self._cases[i]["fault_label"],
                "severity":    self._cases[i]["severity"],
                "summary":     self._cases[i]["description"][:300],
                "response":    self._cases[i]["typical_response"],
                "similarity":  round(float(sims[i]), 4),
                "rank":        rank + 1,
            }
            for rank, i in enumerate(top_idx)
        ]

