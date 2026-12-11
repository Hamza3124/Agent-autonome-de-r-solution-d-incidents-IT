"""Ingestion ServiceNow et recherche RAG ChromaDB (module 1).

Collection : ``incident_history``.

Chaque document reprend le symptôme (``u_symptom``) et le code de clôture
(``closed_code`` dans le CSV UCI ; exposé aussi sous le nom ``close_code``).
Les valeurs du jeu UCI sont anonymisées (``Symptom 72``, ``code 5``) : la
recherche rapproche néanmoins catégorie, priorité et libellés.

Embeddings, dans cet ordre :
- ``AIOPS_EMBEDDINGS=hash`` : vecteurs locaux, sans téléchargement (démo / CI)
- ``ollama`` : ``OllamaEmbeddings`` (modèle ``AIOPS_EMBED_MODEL``, défaut
  ``nomic-embed-text``)
- défaut : fonction Chroma ``DefaultEmbeddingFunction`` (all-MiniLM-L6-v2)

Si le modèle MiniLM ou Ollama est indisponible, repli automatique sur le hash.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

from src.utils.paths import PROJECT_ROOT, incident_csv_path

COLLECTION_NAME = "incident_history"
_TOKEN = re.compile(r"\w+", re.UNICODE)

_client: Any = None
_collection: Any = None
_backend_name: str = ""


def persist_directory() -> Path:
    override = os.environ.get("AIOPS_CHROMA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return PROJECT_ROOT / ".chroma"


def ingest_limit() -> int:
    raw = os.environ.get("AIOPS_INGEST_LIMIT", "400")
    try:
        return max(1, int(raw))
    except ValueError:
        return 400


def _hash_embedding_type() -> type:
    """Sous-classe Chroma enregistrable (évite le mode legacy)."""
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

    class HashEmbeddingFunction(EmbeddingFunction[Documents]):
        """Sac de tokens stable, dimension 384, pour un RAG hors-ligne."""

        def __init__(self, dim: int = 384) -> None:
            self.dim = dim

        @staticmethod
        def name() -> str:
            return "hash_bow"

        def get_config(self) -> dict[str, int]:
            return {"dim": self.dim}

        @staticmethod
        def build_from_config(config: dict[str, Any]) -> HashEmbeddingFunction:
            return HashEmbeddingFunction(dim=int(config.get("dim", 384)))

        def default_space(self) -> str:
            return "cosine"

        def __call__(self, input: Documents) -> Embeddings:
            vectors: Embeddings = []
            width = self.dim
            for text in input:
                bucket = [0.0] * width
                for token in _TOKEN.findall(text.lower()):
                    digest = hashlib.sha256(token.encode("utf-8")).digest()
                    index = int.from_bytes(digest[:2], "little") % width
                    sign = 1.0 if digest[2] % 2 == 0 else -1.0
                    bucket[index] += sign
                norm = math.sqrt(sum(value * value for value in bucket)) or 1.0
                vectors.append([value / norm for value in bucket])
            return vectors

    return HashEmbeddingFunction


def _requested_backend() -> str:
    return os.environ.get("AIOPS_EMBEDDINGS", "minilm").strip().lower()


def _build_embedding(backend: str) -> tuple[Any, str]:
    if backend == "hash":
        return _hash_embedding_type()(), "hash"
    if backend == "ollama":
        from langchain_ollama import OllamaEmbeddings

        model = os.environ.get("AIOPS_EMBED_MODEL", "nomic-embed-text")

        class _OllamaFunction:
            def __init__(self) -> None:
                self._inner = OllamaEmbeddings(model=model)

            @staticmethod
            def name() -> str:
                return "ollama"

            def __call__(self, input: list[str]) -> list[list[float]]:
                return self._inner.embed_documents(list(input))

            def embed_query(self, input: Any) -> list[list[float]]:
                text = input if isinstance(input, str) else input[0]
                return [self._inner.embed_query(text)]

        return _OllamaFunction(), "ollama"

    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    function = DefaultEmbeddingFunction()
    probe = function(["incident apache cpu"])
    if not probe or not probe[0]:
        raise RuntimeError("DefaultEmbeddingFunction n'a renvoyé aucun vecteur")
    return function, "minilm"


def _open_collection(rebuild: bool = False) -> Any:
    global _client, _collection, _backend_name
    if _collection is not None and not rebuild:
        return _collection

    import chromadb

    backend = _requested_backend()
    try:
        embedding, used = _build_embedding(backend)
    except Exception as exc:
        if backend == "hash":
            raise
        embedding, used = _build_embedding("hash")
        used = f"hash (repli après échec {backend}: {exc.__class__.__name__})"

    persist_directory().mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_directory()))
    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    try:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        message = str(exc).lower()
        if "embedding" not in message and "dimension" not in message:
            raise
        client.delete_collection(COLLECTION_NAME)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding,
            metadata={"hnsw:space": "cosine"},
        )
    _client = client
    _collection = collection
    _backend_name = used
    return collection


def close_store() -> None:
    """Ferme le client persistant pour libérer les fichiers (Windows)."""
    global _client, _collection, _backend_name
    client = _client
    _client = None
    _collection = None
    _backend_name = ""
    if client is None:
        return
    try:
        client.close()
    except Exception:
        return


def embedding_backend() -> str:
    """Nom du backend effectivement utilisé après ouverture."""
    if not _backend_name:
        _open_collection()
    return _backend_name


def _row_rank(state: str) -> int:
    order = {"closed": 3, "resolved": 2, "active": 1}
    return order.get(state.strip().lower(), 0)


def _document_from_row(row: dict[str, str]) -> str:
    symptom = (row.get("u_symptom") or "").strip()
    close_code = (row.get("closed_code") or row.get("close_code") or "").strip()
    return (
        f"Incident {row.get('number', '').strip()}. "
        f"État {row.get('incident_state', '').strip()}. "
        f"Catégorie {row.get('category', '').strip()}. "
        f"Sous-catégorie {row.get('subcategory', '').strip()}. "
        f"Symptôme {symptom}. "
        f"Priorité {row.get('priority', '').strip()}. "
        f"Impact {row.get('impact', '').strip()}. "
        f"Urgence {row.get('urgency', '').strip()}. "
        f"Code de clôture {close_code}."
    )


def load_incident_rows(csv_path: Path | None = None, limit: int | None = None) -> list[dict[str, str]]:
    """Dédoublonne le journal UCI (une ligne par numéro, clôture prioritaire)."""
    path = csv_path or incident_csv_path()
    if not path.exists():
        return []
    cap = ingest_limit() if limit is None else limit
    chosen: dict[str, dict[str, str]] = {}
    ranks: dict[str, int] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            number = (row.get("number") or "").strip()
            if not number:
                continue
            rank = _row_rank(row.get("incident_state") or "")
            cleaned = {key: (value or "").strip() for key, value in row.items()}
            if number not in chosen:
                if len(chosen) >= cap:
                    break
                chosen[number] = cleaned
                ranks[number] = rank
            elif rank >= ranks[number]:
                chosen[number] = cleaned
                ranks[number] = rank
    return list(chosen.values())


def ingest_incidents(rebuild: bool = False, limit: int | None = None) -> int:
    """Charge les incidents dans Chroma. Retourne le nombre de documents écrits."""
    collection = _open_collection(rebuild=rebuild)
    if not rebuild and collection.count() > 0:
        return int(collection.count())

    rows = load_incident_rows(limit=limit)
    if not rows:
        return 0

    documents: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, str]] = []
    for row in rows:
        number = row.get("number") or f"row-{len(ids)}"
        symptom = row.get("u_symptom") or ""
        close_code = row.get("closed_code") or row.get("close_code") or ""
        documents.append(_document_from_row(row))
        ids.append(number)
        metadatas.append(
            {
                "number": number,
                "u_symptom": symptom,
                "close_code": close_code,
                "category": row.get("category") or "",
                "priority": row.get("priority") or "",
            }
        )

    batch = 128
    for start in range(0, len(documents), batch):
        collection.upsert(
            ids=ids[start : start + batch],
            documents=documents[start : start + batch],
            metadatas=metadatas[start : start + batch],
        )
    return len(documents)


def query_similar_incidents(query_text: str, k: int = 3) -> list[str]:
    """Retourne jusqu'à ``k`` incidents proches : symptôme et code de clôture."""
    if not query_text.strip():
        return []
    written = ingest_incidents()
    if written <= 0:
        return []
    collection = _open_collection()
    result = collection.query(query_texts=[query_text], n_results=max(1, k))
    documents = (result.get("documents") or [[]])[0] or []
    metadatas = (result.get("metadatas") or [[]])[0] or []
    lines: list[str] = []
    for document, meta in zip(documents, metadatas):
        meta = meta or {}
        symptom = meta.get("u_symptom") or "?"
        close_code = meta.get("close_code") or "?"
        number = meta.get("number") or "?"
        lines.append(
            f"{number} | u_symptom={symptom} | close_code={close_code} | {document}"
        )
    return lines
