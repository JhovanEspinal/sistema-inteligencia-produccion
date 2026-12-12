from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
KNOWLEDGE_DIR = DATA_DIR / "conocimiento"
CATALOG_SEED_PATH = DATA_DIR / "catalogo" / "seed.sql"
RUNTIME_DIR = PROJECT_DIR / ".runtime"
CATALOG_DB_PATH = RUNTIME_DIR / "catalogo.db"


def is_blank(secret: SecretStr | None) -> bool:
    return secret is None or not secret.get_secret_value().strip()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["anthropic", "openai", "ollama"] = Field(description="Proveedor de los modelos de lenguaje.")
    supervisor_model: str = Field(min_length=1, description="Modelo del supervisor.")
    worker_model: str = Field(min_length=1, description="Modelo de los especialistas y del redactor.")
    anthropic_api_key: SecretStr | None = Field(default=None, description="Clave de Anthropic.")
    openai_api_key: SecretStr | None = Field(default=None, description="Clave de OpenAI.")
    ollama_base_url: str | None = Field(default=None, description="Dirección del servidor de Ollama.")

    pinecone_api_key: SecretStr = Field(description="Clave de Pinecone.")
    pinecone_index_name: str = Field(pattern=r"^[a-z0-9-]{1,45}$", description="Nombre del índice Serverless.")
    pinecone_namespace: str = Field(min_length=1, description="Partición del índice para esta base documental.")
    pinecone_cloud: str = Field(min_length=1, description="Nube del índice Serverless.")
    pinecone_region: str = Field(min_length=1, description="Región del índice Serverless.")
    embedding_provider: Literal["huggingface", "openai"] = Field(description="Origen de los embeddings.")
    embedding_model: str = Field(min_length=1, description="Modelo de embeddings.")
    embedding_dimension: int = Field(gt=0, description="Dimensión de los vectores del modelo.")
    embedding_query_prefix: str = Field(default="", description="Prefijo de las consultas, por ejemplo 'query: '.")
    embedding_passage_prefix: str = Field(default="", description="Prefijo de los fragmentos, por ejemplo 'passage: '.")
    ingest_on_startup: bool = Field(default=True, description="Sincroniza la base documental con Pinecone al arrancar.")

    redis_url: str = Field(default="redis://localhost:6379/0", description="Conexión a Redis.")
    worker_concurrency: int = Field(default=5, ge=1, le=50, description="Trabajos atendidos en paralelo.")
    run_worker_in_api: bool = Field(default=True, description="Si el worker corre dentro de la API.")
    job_ttl_s: int = Field(default=7 * 24 * 60 * 60, gt=0, description="Segundos que se conserva un trabajo.")

    tracing_backend: Literal["phoenix", "langsmith", "none"] = Field(default="phoenix", description="Destino de las trazas.")
    phoenix_collector_endpoint: str = Field(
        default="http://localhost:6006/v1/traces", description="Colector OTLP HTTP de Arize Phoenix."
    )
    phoenix_project_name: str = Field(default="sistema-inteligencia", description="Proyecto de Phoenix.")
    langsmith_api_key: SecretStr | None = Field(default=None, description="Clave de LangSmith.")
    langsmith_project: str = Field(default="sistema-inteligencia", description="Proyecto de LangSmith.")

    @model_validator(mode="after")
    def required_keys_are_present(self) -> "Settings":
        required = {
            "PINECONE_API_KEY": is_blank(self.pinecone_api_key),
            "ANTHROPIC_API_KEY": self.llm_provider == "anthropic" and is_blank(self.anthropic_api_key),
            "OPENAI_API_KEY": (self.llm_provider == "openai" or self.embedding_provider == "openai")
            and is_blank(self.openai_api_key),
            "LANGSMITH_API_KEY": self.tracing_backend == "langsmith" and is_blank(self.langsmith_api_key),
        }
        missing = [name for name, is_missing in required.items() if is_missing]
        if missing:
            raise ValueError(f"Faltan variables de entorno: {', '.join(missing)}")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
