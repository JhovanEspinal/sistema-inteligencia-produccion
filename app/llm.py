from dataclasses import dataclass

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.settings import Settings

MAX_TOKENS = 1024
REQUEST_TIMEOUT_S = 60
SDK_RETRIES_DISABLED = 0


@dataclass(frozen=True)
class RoleModels:
    supervisor: BaseChatModel
    researcher: BaseChatModel
    analyst: BaseChatModel
    synthesizer: BaseChatModel


def build_chat_model(settings: Settings, name: str) -> BaseChatModel:
    if settings.llm_provider == "ollama":
        return ChatOllama(model=name, temperature=0, num_predict=MAX_TOKENS, base_url=settings.ollama_base_url)
    if settings.llm_provider == "openai":
        return ChatOpenAI(
            model=name,
            temperature=0,
            max_tokens=MAX_TOKENS,
            timeout=REQUEST_TIMEOUT_S,
            max_retries=SDK_RETRIES_DISABLED,
            api_key=settings.openai_api_key,
        )
    return ChatAnthropic(
        model=name,
        max_tokens=MAX_TOKENS,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=SDK_RETRIES_DISABLED,
        api_key=settings.anthropic_api_key,
    )


def build_models(settings: Settings) -> RoleModels:
    supervisor = build_chat_model(settings, settings.supervisor_model)
    worker = build_chat_model(settings, settings.worker_model)
    return RoleModels(supervisor=supervisor, researcher=worker, analyst=worker, synthesizer=worker)
