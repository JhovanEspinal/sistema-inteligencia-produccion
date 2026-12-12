import asyncio
import logging
from typing import Any

import aiohttp
from pinecone import PineconeAsyncio, ServerlessSpec

from app.settings import Settings

log = logging.getLogger("sistema")

SIMILARITY_METRIC = "cosine"
INDEX_READY_TIMEOUT_S = 120
RATE_LIMITED_STATUS = 429
FIRST_SERVER_ERROR_STATUS = 500


class IndexConfigMismatch(Exception): ...


def is_transient(error: BaseException) -> bool:
    if isinstance(error, (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError)):
        return True
    status = getattr(error, "status", None)
    return isinstance(status, int) and (status == RATE_LIMITED_STATUS or status >= FIRST_SERVER_ERROR_STATUS)


def validate_index(description: Any, settings: Settings) -> None:
    if description.dimension != settings.embedding_dimension:
        raise IndexConfigMismatch(
            f"El índice {settings.pinecone_index_name!r} tiene dimensión {description.dimension} y el "
            f"modelo {settings.embedding_model} produce {settings.embedding_dimension}. "
            "Usa otro PINECONE_INDEX_NAME o el modelo de embeddings con el que se creó."
        )
    if description.metric != SIMILARITY_METRIC:
        raise IndexConfigMismatch(
            f"El índice {settings.pinecone_index_name!r} usa la métrica {description.metric!r} y este "
            f"sistema necesita {SIMILARITY_METRIC!r}."
        )
    if not description.status.ready:
        raise IndexConfigMismatch(f"El índice {settings.pinecone_index_name!r} todavía se está inicializando.")


async def ensure_index(client: PineconeAsyncio, settings: Settings) -> str:
    name = settings.pinecone_index_name
    if await client.has_index(name):
        description = await client.describe_index(name)
        log.info("El índice %s ya existe", name)
    else:
        log.info("Creando el índice Serverless %s (dimensión %d)", name, settings.embedding_dimension)
        description = await client.create_index(
            name=name,
            dimension=settings.embedding_dimension,
            metric=SIMILARITY_METRIC,
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            timeout=INDEX_READY_TIMEOUT_S,
        )
    validate_index(description, settings)
    return description.host
