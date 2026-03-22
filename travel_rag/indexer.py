import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from travel_rag.config import AppConfig, DEFAULT_CONFIG


@dataclass
class LoadedState:
    index: VectorStoreIndex
    fingerprint: str
    doc_count: int
    chunk_count: int


def parse_front_matter(raw_text: str) -> Tuple[Dict[str, str], str]:
    if not raw_text.startswith("---\n"):
        return {}, raw_text

    lines = raw_text.splitlines()
    metadata: Dict[str, str] = {}
    end_index = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_index = index
            break
        key, _, value = line.partition(":")
        cleaned = value.strip().strip('"')
        metadata[key.strip()] = cleaned

    if end_index is None:
        return {}, raw_text

    body = "\n".join(lines[end_index + 1 :]).strip()
    return metadata, body


def compute_docs_manifest(docs_dir: Path) -> Dict[str, object]:
    entries: List[Dict[str, str]] = []
    digest = hashlib.sha256()
    for path in sorted(docs_dir.glob("*.md")):
        content = path.read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        digest.update(path.name.encode("utf-8"))
        digest.update(file_hash.encode("utf-8"))
        entries.append({"name": path.name, "sha256": file_hash})

    return {
        "doc_count": len(entries),
        "documents": entries,
        "fingerprint": digest.hexdigest(),
    }


def load_documents(docs_dir: Path) -> List[Document]:
    documents: List[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        metadata["file_name"] = path.name
        metadata["file_path"] = str(path)
        documents.append(Document(text=body, metadata=metadata))
    return documents


class TravelIndex:
    def __init__(self, config: AppConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.config.ensure_directories()
        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(
            path=str(self.config.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embed_model: Optional[HuggingFaceEmbedding] = None
        self._llm: Optional[Ollama] = None
        self._state: Optional[LoadedState] = None

    @property
    def llm(self) -> Ollama:
        self._ensure_models()
        if self._llm is None:
            raise RuntimeError("Ollama model was not initialized.")
        return self._llm

    def get_status(self) -> Dict[str, object]:
        manifest = compute_docs_manifest(self.config.docs_dir)
        chunk_count = 0
        try:
            collection = self._client.get_collection(self.config.collection_name)
            chunk_count = collection.count()
        except Exception:
            chunk_count = 0
        return {
            "docs_dir": str(self.config.docs_dir),
            "storage_dir": str(self.config.chroma_dir),
            "doc_count": manifest["doc_count"],
            "fingerprint": manifest["fingerprint"],
            "chunk_count": chunk_count,
            "embedding_model": self.config.embedding_model,
            "ollama_model": self.config.ollama_model,
        }

    def ensure_index(self, force_rebuild: bool = False) -> LoadedState:
        with self._lock:
            self._ensure_models()
            manifest = compute_docs_manifest(self.config.docs_dir)
            fingerprint = str(manifest["fingerprint"])
            if manifest["doc_count"] == 0:
                raise FileNotFoundError(
                    f"No markdown files found in {self.config.docs_dir}. Crawl some URLs first."
                )

            if not force_rebuild and self._state and self._state.fingerprint == fingerprint:
                return self._state

            previous_manifest = self._read_manifest()
            collection_exists = self._collection_exists()
            should_rebuild = force_rebuild or not collection_exists
            should_rebuild = should_rebuild or previous_manifest.get("fingerprint") != fingerprint

            if should_rebuild:
                index, chunk_count = self._rebuild_index()
            else:
                index, chunk_count = self._load_existing_index()

            self._state = LoadedState(
                index=index,
                fingerprint=fingerprint,
                doc_count=int(manifest["doc_count"]),
                chunk_count=chunk_count,
            )
            self._write_manifest(
                {
                    **manifest,
                    "chunk_count": chunk_count,
                    "config": asdict(self.config),
                }
            )
            return self._state

    def _ensure_models(self) -> None:
        if self._embed_model is None:
            self._embed_model = HuggingFaceEmbedding(model_name=self.config.embedding_model)
        if self._llm is None:
            self._llm = Ollama(
                model=self.config.ollama_model,
                base_url=self.config.ollama_base_url,
                request_timeout=self.config.request_timeout,
                temperature=0.1,
            )
        Settings.embed_model = self._embed_model
        Settings.llm = self._llm
        Settings.text_splitter = SentenceSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

    def _collection_exists(self) -> bool:
        try:
            self._client.get_collection(self.config.collection_name)
            return True
        except Exception:
            return False

    def _rebuild_index(self) -> Tuple[VectorStoreIndex, int]:
        if self._collection_exists():
            self._client.delete_collection(self.config.collection_name)

        collection = self._client.get_or_create_collection(self.config.collection_name)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        documents = load_documents(self.config.docs_dir)
        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
        return index, collection.count()

    def _load_existing_index(self) -> Tuple[VectorStoreIndex, int]:
        collection = self._client.get_collection(self.config.collection_name)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        return index, collection.count()

    def _read_manifest(self) -> Dict[str, object]:
        if not self.config.manifest_path.exists():
            return {}
        return json.loads(self.config.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, manifest: Dict[str, object]) -> None:
        self.config.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
