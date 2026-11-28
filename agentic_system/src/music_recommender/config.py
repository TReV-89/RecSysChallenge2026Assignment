import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DIR = PROJECT_ROOT.parent / "prepared-dataset-eda" / "eda"


class Settings(BaseModel):
    data_dir: Path = PROJECT_ROOT / "data"
    cache_dir: Path = PROJECT_ROOT / ".cache"
    groq_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = None
    llm_provider: Literal["groq", "openrouter", "ollama"] = "groq"
    explanation_provider: Literal["same", "openrouter"] = "openrouter"
    openrouter_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    openrouter_output_method: str = "function_calling"
    ollama_model: str = "qwen3:1.7b"
    ollama_base_url: str = "http://localhost:11434/v1"
    output_method: str = "json_schema"
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=8, ge=1)
    track_embedding_column: str = "metadata-qwen3_embedding_0.6b"
    dimension: int = 1024
    candidate_count: int = 24
    neighbor_count: int = 8
    cf_history_mode: Literal["official_test", "internal_validation"] = "official_test"
    cf_neighbor_similarity: Literal["cosine", "population_centered"] = "cosine"
    cf_adapter_weights_path: Path | None = None
    cf_adapter_users_path: Path | None = None
    max_output_tokens: int = 1200
    react_max_output_tokens: int | None = Field(default=None, ge=256)
    provider_call_delay: float = Field(default=0, ge=0)

    def api_key(self) -> str:
        """Read credentials only when needed; never store them in run manifests."""
        if self.llm_provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY") or os.getenv("OPEN_ROUTER_API_KEY") or ""
        if self.llm_provider == "ollama":
            return "ollama"  # Required by OpenAI clients; ignored by the local server.
        return os.getenv("GROQ_API_KEY", "")

    @property
    def model_name(self) -> str:
        if self.llm_provider == "openrouter":
            return self.openrouter_model
        if self.llm_provider == "ollama":
            return self.ollama_model
        return self.groq_model

    @property
    def structured_output_method(self) -> str:
        return (
            self.openrouter_output_method
            if self.llm_provider == "openrouter"
            else self.output_method
        )

    @classmethod
    def from_env(
        cls, *, cf_history_mode: Literal["official_test", "internal_validation"] | None = None
    ) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")

        def artifact_path(name: str) -> Path | None:
            value = os.getenv(name)
            if not value:
                return None
            path = Path(value)
            return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

        mode = cf_history_mode or os.getenv("CF_HISTORY_MODE", "official_test")
        enabled_value = os.getenv("CF_PROFILE_ADAPTER_ENABLED", "1").strip().lower()
        if enabled_value not in {"0", "1"}:
            raise ValueError("CF_PROFILE_ADAPTER_ENABLED must be 0 or 1")
        weights_override = artifact_path("CF_ADAPTER_WEIGHTS_PATH")
        users_override = artifact_path("CF_ADAPTER_USERS_PATH")
        use_adapter = enabled_value == "1" and (
            os.getenv("TALKPLAY_CATALOG", "catalog") != "sample"
            or weights_override is not None or users_override is not None
        )
        if use_adapter:
            if weights_override is not None or users_override is not None:
                weights_path, users_path = weights_override, users_override
            else:
                suffix = "official" if mode == "official_test" else "final"
                weights_path = ADAPTER_DIR / f"culture_adapter_{suffix}_weights.npz"
                users_path = ADAPTER_DIR / f"culture_adapter_{suffix}_users.npz"
        else:
            weights_path = users_path = None

        result = cls(
            llm_provider=os.getenv("LLM_PROVIDER") or "groq",
            openrouter_model=os.getenv("OPENROUTER_MODEL")
            or os.getenv("OPEN_ROUTER_MODEL")
            or "nvidia/nemotron-3-ultra-550b-a55b:free",
            openrouter_output_method=os.getenv("OPENROUTER_OUTPUT_METHOD") or "function_calling",
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:1.7b"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            groq_reasoning_effort=os.getenv("GROQ_REASONING_EFFORT") or None,
            output_method=os.getenv("GROQ_OUTPUT_METHOD", "json_schema"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "8")),
            cf_history_mode=mode,
            cf_neighbor_similarity=(
                os.getenv("CF_NEIGHBOR_SIMILARITY", "population_centered")
                if use_adapter else "cosine"
            ),
            cf_adapter_weights_path=weights_path,
            cf_adapter_users_path=users_path,
            track_embedding_column=os.getenv(
                "TRACK_EMBEDDING_COLUMN", "metadata-qwen3_embedding_0.6b"
            ),
        )
        # Keep model/data downloads within this project, not the user's global cache.
        os.environ.setdefault("HF_HOME", str(result.cache_dir / "huggingface"))
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        return result
