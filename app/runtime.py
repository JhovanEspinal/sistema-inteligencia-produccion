import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.checkpoint.redis.jsonplus_redis import JsonPlusRedisSerializer
from langgraph.graph.state import CompiledStateGraph
from pinecone import PineconeAsyncio
from redis.asyncio import Redis

from app.domain.catalog import ensure_catalog
from app.graph.builder import build_graph
from app.graph.state import (
    AnalysisReport,
    ApprovalDecision,
    Contribution,
    DocumentFragment,
    ProductAnalysis,
    ProductFindings,
    RatingStats,
    ResearchReport,
    Review,
    SentimentSummary,
    SourceRef,
    ValidationReport,
)
from app.jobs import JobStore, ReportStore
from app.llm import build_models
from app.observability import configure_tracing
from app.rag.documents import prepare_chunks
from app.rag.embeddings import build_embeddings, verify_embedding_dimension
from app.rag.index import ensure_index
from app.rag.ingest import ingest, namespace_vector_count
from app.rag.retriever import RAGSystem
from app.settings import KNOWLEDGE_DIR, Settings

log = logging.getLogger("sistema")

STATE_TYPES = (
    Review,
    ProductFindings,
    DocumentFragment,
    ResearchReport,
    RatingStats,
    SentimentSummary,
    ProductAnalysis,
    AnalysisReport,
    ValidationReport,
    SourceRef,
    Contribution,
    ApprovalDecision,
)


def state_serializer() -> JsonPlusRedisSerializer:
    symbols = [(*cls.__module__.split("."), cls.__name__) for cls in STATE_TYPES]
    return JsonPlusRedisSerializer(allowed_json_modules=symbols, allowed_msgpack_modules=STATE_TYPES)


@dataclass(frozen=True)
class Runtime:
    redis: Redis
    jobs: JobStore
    reports: ReportStore
    graph: CompiledStateGraph


@asynccontextmanager
async def open_runtime(settings: Settings) -> AsyncIterator[Runtime]:
    configure_tracing(settings)
    await asyncio.to_thread(ensure_catalog)
    models = build_models(settings)
    embeddings = await asyncio.to_thread(build_embeddings, settings)
    await verify_embedding_dimension(embeddings, settings)
    chunks = await asyncio.to_thread(prepare_chunks, KNOWLEDGE_DIR)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        async with PineconeAsyncio(api_key=settings.pinecone_api_key.get_secret_value()) as pinecone:
            host = await ensure_index(pinecone, settings)
            async with pinecone.IndexAsyncio(host=host) as index:
                if settings.ingest_on_startup:
                    await ingest(index, embeddings, chunks, settings.pinecone_namespace)
                elif await namespace_vector_count(index, settings.pinecone_namespace) != len(chunks):
                    log.warning("El namespace no coincide con la base documental local: activa INGEST_ON_STARTUP")
                rag = RAGSystem(chunks, index, embeddings, settings.pinecone_namespace)
                async with AsyncRedisSaver.from_conn_string(settings.redis_url) as checkpointer:
                    checkpointer.serde = state_serializer()
                    reports = ReportStore(redis)
                    yield Runtime(
                        redis=redis,
                        jobs=JobStore(redis, settings.job_ttl_s),
                        reports=reports,
                        graph=build_graph(models, rag, checkpointer, reports),
                    )
    finally:
        await redis.aclose()
