import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from app.rag.documents import TEXT_METADATA_KEY
from app.rag.index import is_transient

log = logging.getLogger("sistema")

UPSERT_BATCH_SIZE = 100
DELETE_BATCH_SIZE = 1000
LIST_PAGE_SIZE = 100
MAX_UPSERT_ATTEMPTS = 5
BACKOFF_INITIAL_S = 1
BACKOFF_MAX_S = 30
COUNT_TIMEOUT_S = 60
COUNT_POLL_INTERVAL_S = 2


@dataclass(frozen=True)
class IngestReport:
    fragmentos: int
    nuevos: int
    eliminados: int
    lotes: int
    vectores_en_namespace: int


async def namespace_vector_count(index: Any, namespace: str) -> int:
    stats = await index.describe_index_stats()
    return stats.to_dict().get("namespaces", {}).get(namespace, {}).get("vector_count", 0)


async def indexed_ids(index: Any, namespace: str) -> set[str]:
    if await namespace_vector_count(index, namespace) == 0:
        return set()
    ids: set[str] = set()
    async for page in index.list(namespace=namespace, limit=LIST_PAGE_SIZE):
        ids.update(page)
    return ids


@retry(
    retry=retry_if_exception(is_transient),
    wait=wait_exponential_jitter(initial=BACKOFF_INITIAL_S, max=BACKOFF_MAX_S),
    stop=stop_after_attempt(MAX_UPSERT_ATTEMPTS),
    reraise=True,
)
async def upsert_vectors(index: Any, vectors: list[tuple], namespace: str) -> None:
    await index.upsert(vectors=vectors, namespace=namespace)


async def upsert_chunks(index: Any, embeddings: Embeddings, chunks: list[Document], namespace: str) -> int:
    batches = 0
    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch = chunks[start:start + UPSERT_BATCH_SIZE]
        values = await embeddings.aembed_documents([chunk.page_content for chunk in batch])
        vectors = [
            (chunk.id, vector, {**chunk.metadata, TEXT_METADATA_KEY: chunk.page_content})
            for chunk, vector in zip(batch, values)
        ]
        await upsert_vectors(index, vectors, namespace)
        batches += 1
        log.info("Lote %d: %d vectores subidos a Pinecone", batches, len(vectors))
    return batches


async def delete_stale(index: Any, stale_ids: list[str], namespace: str) -> None:
    for start in range(0, len(stale_ids), DELETE_BATCH_SIZE):
        await index.delete(ids=stale_ids[start:start + DELETE_BATCH_SIZE], namespace=namespace)


async def wait_for_count(index: Any, namespace: str, expected: int) -> int:
    deadline = time.monotonic() + COUNT_TIMEOUT_S
    count = await namespace_vector_count(index, namespace)
    while count != expected and time.monotonic() < deadline:
        await asyncio.sleep(COUNT_POLL_INTERVAL_S)
        count = await namespace_vector_count(index, namespace)
    return count


async def ingest(index: Any, embeddings: Embeddings, chunks: list[Document], namespace: str) -> IngestReport:
    wanted = {chunk.id: chunk for chunk in chunks}
    already_indexed = await indexed_ids(index, namespace)
    new_chunks = [chunk for chunk_id, chunk in wanted.items() if chunk_id not in already_indexed]
    stale_ids = sorted(already_indexed - wanted.keys())

    batches = await upsert_chunks(index, embeddings, new_chunks, namespace)
    await delete_stale(index, stale_ids, namespace)
    count = await wait_for_count(index, namespace, len(wanted))
    if count != len(wanted):
        log.warning(
            "Pinecone informa %d vectores y se esperaban %d: puede ser retraso de sus estadísticas.",
            count, len(wanted),
        )
    report = IngestReport(
        fragmentos=len(wanted), nuevos=len(new_chunks), eliminados=len(stale_ids),
        lotes=batches, vectores_en_namespace=count,
    )
    log.info("Ingesta: %s", report)
    return report
