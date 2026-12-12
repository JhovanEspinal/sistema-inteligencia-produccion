import pytest
from pydantic import ValidationError

from app.agents.validator import find_problems
from app.graph.state import DocumentFragment, ResearchReport
from app.rag.documents import prepare_chunks
from app.rag.retriever import tokenize
from app.settings import KNOWLEDGE_DIR, Settings

BASE_SETTINGS = {
    "llm_provider": "anthropic",
    "supervisor_model": "claude-sonnet-5-5",
    "worker_model": "claude-haiku-5-5",
    "anthropic_api_key": "clave",
    "pinecone_api_key": "clave",
    "pinecone_index_name": "indice-prueba",
    "pinecone_namespace": "base",
    "pinecone_cloud": "aws",
    "pinecone_region": "us-east-1",
    "embedding_provider": "huggingface",
    "embedding_model": "intfloat/multilingual-e5-small",
    "embedding_dimension": 384,
}


def test_settings_require_models_and_index_from_the_environment():
    with pytest.raises(ValidationError, match="supervisor_model"):
        Settings(_env_file=None, **{key: value for key, value in BASE_SETTINGS.items() if key != "supervisor_model"})


def test_settings_reject_a_blank_provider_key():
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        Settings(_env_file=None, **{**BASE_SETTINGS, "anthropic_api_key": " "})


def test_settings_reject_an_invalid_index_name():
    with pytest.raises(ValidationError, match="pinecone_index_name"):
        Settings(_env_file=None, **{**BASE_SETTINGS, "pinecone_index_name": "Índice Con Espacios"})


def test_tokenizer_keeps_error_codes_and_their_parts():
    assert tokenize("¿Qué es el código E-17?") == ["código", "e-17", "e", "17"]


def test_chunks_are_stable_and_carry_their_category():
    first, second = prepare_chunks(KNOWLEDGE_DIR), prepare_chunks(KNOWLEDGE_DIR)
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert {chunk.metadata["category"] for chunk in first} == {"manuales", "politicas", "soporte"}
    assert all(chunk.metadata["tokens"] <= 600 for chunk in first)


def test_documentation_only_research_needs_no_analysis():
    fragment = DocumentFragment(
        chunk_id="garantia-1-0-x", fuente="garantia.md", seccion="Cobertura", pagina=1, categoria="politicas", texto="12 meses"
    )
    research = ResearchReport(version=1, productos=[], documentos=[fragment], resumen="")
    assert find_problems(research, None) == []
    assert find_problems(None, None) == ["No hay investigación."]
