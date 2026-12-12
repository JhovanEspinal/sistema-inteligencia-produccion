from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.rag.index import IndexConfigMismatch
from app.settings import Settings

DIMENSION_PROBE = "dimension"


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True, "prompt": settings.embedding_passage_prefix},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": settings.embedding_query_prefix},
    )


async def verify_embedding_dimension(embeddings: Embeddings, settings: Settings) -> None:
    measured = len(await embeddings.aembed_query(DIMENSION_PROBE))
    if measured != settings.embedding_dimension:
        raise IndexConfigMismatch(
            f"El modelo {settings.embedding_model} produce {measured} dimensiones y EMBEDDING_DIMENSION "
            f"declara {settings.embedding_dimension}."
        )
