"""
Local LLM Service — Phase 9
Shared service providing access to the local Qwen3 4B model running on Ollama with GPU acceleration.
"""

from __future__ import annotations

import os
import re
import urllib.request
import json
from typing import Any, Dict, Optional
from langchain_ollama import ChatOllama

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b"
DEFAULT_OLLAMA_TEMPERATURE = 0.1


class LocalLLMService:
    """
    Centralized service for managing and instantiating the local Ollama LLM.
    Used by all multi-agent nodes (Supervisor, Document, Clause, Risk, Explanation).
    """

    _mock_llm: Optional[Any] = None
    _llm_cache: Dict[tuple, Any] = {}

    @classmethod
    def set_mock_llm(cls, mock_llm: Optional[Any]):
        """Set a mock LLM instance for unit testing."""
        cls._mock_llm = mock_llm

    @classmethod
    def is_enabled(cls) -> bool:
        """
        Return True if local LLM is enabled.
        Can be disabled during unit/regression tests via ENABLE_LOCAL_LLM=false or MOCK_LOCAL_LLM=true.
        """
        if cls._mock_llm is not None:
            return True
        if os.getenv("MOCK_LOCAL_LLM", "").lower() in ("true", "1", "yes"):
            return False
        if os.getenv("ENABLE_LOCAL_LLM", "true").lower() in ("false", "0", "no"):
            return False
        return True

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None,
    ):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.num_predict = num_predict
        env_temp = os.getenv("OLLAMA_TEMPERATURE")
        if temperature is not None:
            self.temperature = temperature
        elif env_temp is not None:
            try:
                self.temperature = float(env_temp)
            except ValueError:
                self.temperature = DEFAULT_OLLAMA_TEMPERATURE
        else:
            self.temperature = DEFAULT_OLLAMA_TEMPERATURE

    def get_llm(self) -> Any:
        """
        Return a configured ChatOllama instance with reasoning/thinking disabled,
        or mock LLM if set / raise if disabled in unit tests.
        """
        if self._mock_llm is not None:
            return self._mock_llm

        if not self.is_enabled():
            raise RuntimeError(
                "Local LLM is disabled for unit tests (ENABLE_LOCAL_LLM=false or MOCK_LOCAL_LLM=true)."
            )

        cache_key = (self.model, self.base_url, self.temperature, self.num_predict)
        if cache_key not in LocalLLMService._llm_cache:
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "base_url": self.base_url,
                "temperature": self.temperature,
                "reasoning": False,
                "keep_alive": "10m",
            }
            if self.num_predict is not None:
                kwargs["num_predict"] = self.num_predict
            LocalLLMService._llm_cache[cache_key] = ChatOllama(**kwargs)
        return LocalLLMService._llm_cache[cache_key]

    def check_availability(self) -> Dict[str, Any]:
        """
        Check if Ollama server is running and if the configured model is installed.
        Returns a dict: {"provider": "ollama", "model": str, "available": bool, "details": str}
        """
        tags_url = f"{self.base_url.rstrip('/')}/api/tags"
        try:
            req = urllib.request.Request(tags_url, headers={"User-Agent": "DemystifyingLegalDocs/1.0"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status != 200:
                    return {
                        "provider": "ollama",
                        "model": self.model,
                        "available": False,
                        "details": f"Ollama returned HTTP status {resp.status}",
                    }
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]
                # Match model name either exactly or prefix
                model_found = any(self.model in m or m.startswith(self.model) for m in models)
                return {
                    "provider": "ollama",
                    "model": self.model,
                    "available": model_found,
                    "details": "Model ready" if model_found else f"Model '{self.model}' not found in installed models: {models}",
                }
        except Exception as exc:
            return {
                "provider": "ollama",
                "model": self.model,
                "available": False,
                "details": f"Ollama not reachable at {self.base_url}: {exc}",
            }

    @staticmethod
    def clean_llm_response(content: Any) -> str:
        """
        Safely convert model response content to clean text:
        1. Handles str, list of chunks/parts, or dict content safely.
        2. Applies secondary safeguard regex to strip any <think>...</think> tags.
        3. Strips residual whitespace.
        """
        if content is None:
            return ""

        if isinstance(content, str):
            raw_text = content
        elif isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif hasattr(p, "text"):
                    parts.append(str(p.text))
                elif isinstance(p, dict):
                    parts.append(str(p.get("text", "")))
                else:
                    parts.append(str(p))
            raw_text = "".join(parts)
        elif isinstance(content, dict):
            raw_text = str(content.get("text", content.get("content", "")))
        else:
            raw_text = str(content)

        # 1. Strip full <think>...</think> blocks if both tags present
        raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)

        # 2. If an un-opened </think> remains, keep only text after the last </think>
        if "</think>" in raw_text:
            raw_text = raw_text.split("</think>")[-1]

        # 3. Strip any stray <think> tag if unclosed
        if "<think>" in raw_text:
            raw_text = raw_text.split("<think>")[0]

        return raw_text.strip()
