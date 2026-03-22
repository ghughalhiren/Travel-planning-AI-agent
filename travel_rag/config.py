from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    docs_dir: Path = PROJECT_ROOT / "docs"
    storage_dir: Path = PROJECT_ROOT / "storage"
    chroma_dir: Path = PROJECT_ROOT / "storage" / "chroma"
    manifest_path: Path = PROJECT_ROOT / "storage" / "index_manifest.json"
    collection_name: str = "travel-rag"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    ollama_model: str = "mistral"
    retrieval_top_k: int = 4
    chunk_size: int = 768
    chunk_overlap: int = 80
    ollama_base_url: str = "http://127.0.0.1:11434"
    request_timeout: float = 120.0
    host: str = "127.0.0.1"
    port: int = 7860

    def ensure_directories(self) -> None:
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = AppConfig()
