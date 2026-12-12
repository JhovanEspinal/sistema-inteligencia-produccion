import logging
import os
from typing import Any

from langchain_core.runnables import RunnableConfig

from app.settings import Settings

log = logging.getLogger("sistema")

PROMPT_VERSION = "final-v1"
GRAPH_RECURSION_LIMIT = 60


def configure_tracing(settings: Settings) -> str:
    if settings.tracing_backend == "phoenix":
        from phoenix.otel import register

        register(
            project_name=settings.phoenix_project_name,
            endpoint=settings.phoenix_collector_endpoint,
            auto_instrument=True,
            batch=True,
        )
        log.info("Trazas OpenInference enviadas a Arize Phoenix: %s", settings.phoenix_collector_endpoint)
    elif settings.tracing_backend == "langsmith":
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        log.info("Trazas enviadas a LangSmith, proyecto %s", settings.langsmith_project)
    else:
        log.warning("Trazas desactivadas (TRACING_BACKEND=none): el sistema queda sin observabilidad externa")
    return settings.tracing_backend


def job_config(job_id: str, conversation_id: str, publish: bool) -> RunnableConfig:
    metadata: dict[str, Any] = {
        "job_id": job_id,
        "conversacion_id": conversation_id,
        "publicar": publish,
        "prompt_version": PROMPT_VERSION,
    }
    return {
        "configurable": {"thread_id": conversation_id, "job_id": job_id},
        "recursion_limit": GRAPH_RECURSION_LIMIT,
        "run_name": "sistema_inteligencia",
        "tags": ["api", f"prompt:{PROMPT_VERSION}"],
        "metadata": metadata,
    }
