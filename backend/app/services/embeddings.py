import os
from pathlib import Path
from typing import List, Optional
import torch
from sentence_transformers import SentenceTransformer

# Project-relative path to the local BGE model (backend/models/bge-small-en-v1.5)
BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "bge-small-en-v1.5"


class EmbeddingService:
    """
    Local embedding service powered by BAAI/bge-small-en-v1.5.
    Executes 100% locally on CUDA (if available) or CPU with zero external API calls.
    Generates 384-dimensional normalized vectors for documents and queries.
    """

    _model_instance: Optional[SentenceTransformer] = None
    _model_device: Optional[str] = None
    _cuda_fallback_warned: bool = False

    def __init__(
        self,
        model_path: Optional[str] = None,
        dimension: int = 384,
        device: Optional[str] = None,
    ):
        env_path = os.getenv("LOCAL_EMBEDDING_PATH")
        if model_path:
            self.model_path = Path(model_path)
        elif env_path:
            self.model_path = Path(env_path) if Path(env_path).is_absolute() else (BASE_DIR / env_path).resolve()
        else:
            self.model_path = DEFAULT_MODEL_PATH

        self.dimension = dimension

        # Determine compute device
        env_device = os.getenv("LOCAL_EMBEDDING_DEVICE")
        if device:
            self.device = device
        elif env_device:
            self.device = env_device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.device == "cuda" and not torch.cuda.is_available():
            if not EmbeddingService._cuda_fallback_warned:
                print("[EmbeddingService] CUDA not available in PyTorch, using CPU.")
                EmbeddingService._cuda_fallback_warned = True
            self.device = "cpu"

    def _get_model(self) -> SentenceTransformer:
        """Lazy initialization of the SentenceTransformer model singleton."""
        if EmbeddingService._model_instance is None or EmbeddingService._model_device != self.device:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Local embedding model directory not found at: {self.model_path}. "
                    "Ensure backend/models/bge-small-en-v1.5 exists."
                )

            # SentenceTransformer on CUDA fallback to CPU if CUDA fails
            target_device = self.device
            try:
                model = SentenceTransformer(str(self.model_path), device=target_device)
            except Exception as exc:
                if target_device == "cuda":
                    print(f"[EmbeddingService] CUDA initialization failed ({exc}), falling back to CPU.")
                    target_device = "cpu"
                    model = SentenceTransformer(str(self.model_path), device=target_device)
                else:
                    raise RuntimeError(f"Failed to load local embedding model: {exc}") from exc

            EmbeddingService._model_instance = model
            EmbeddingService._model_device = target_device
            self.device = target_device

            print(f"Local embedding model: bge-small-en-v1.5")
            print(f"Embedding device: {self.device}")
            print(f"Embedding dimension: {self.dimension}")

        return EmbeddingService._model_instance

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of text strings into 384-dimensional normalized vectors.
        """
        if not texts:
            return []
        model = self._get_model()
        try:
            embeddings = model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return embeddings.tolist()
        except Exception as exc:
            raise RuntimeError(f"Local BGE Embedding Error: {str(exc)}") from exc

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single search query string into a 384-dimensional normalized vector.
        """
        if not text or not text.strip():
            raise ValueError("Search query text cannot be empty.")
        model = self._get_model()
        try:
            embedding = model.encode(
                text.strip(),
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return embedding.tolist()
        except Exception as exc:
            raise RuntimeError(f"Local BGE Embedding Error: {str(exc)}") from exc
