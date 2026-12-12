from typing import Any

import fakeredis
import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.documents import Document
from langgraph.checkpoint.memory import MemorySaver

from app.domain.catalog import ensure_catalog
from app.graph.builder import build_graph
from app.jobs import JobStore, ReportStore
from app.llm import RoleModels
from app.main import app
from app.rag.documents import prepare_chunks
from app.rag.retriever import CANDIDATES_PER_RETRIEVER, TOP_K, LexicalRetriever, tokenize
from app.settings import KNOWLEDGE_DIR
from app.worker import Worker

JOB_TTL_S = 3600


class LexicalOnlyRAG:
    def __init__(self) -> None:
        self.chunks = prepare_chunks(KNOWLEDGE_DIR)

    async def aretrieve(self, query: str, category: str | None = None) -> list[Document]:
        selected = [chunk for chunk in self.chunks if category is None or chunk.metadata["category"] == category]
        retriever = LexicalRetriever.from_documents(selected, preprocess_func=tokenize, k=CANDIDATES_PER_RETRIEVER)
        return (await retriever.ainvoke(query))[:TOP_K]


@pytest.fixture(scope="session", autouse=True)
def catalog() -> None:
    ensure_catalog()


@pytest.fixture(scope="session")
def rag() -> LexicalOnlyRAG:
    return LexicalOnlyRAG()


@pytest.fixture
async def redis():
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
def jobs(redis) -> JobStore:
    return JobStore(redis, JOB_TTL_S)


@pytest.fixture
def checkpointer() -> MemorySaver:
    return MemorySaver()


@pytest.fixture
def make_worker(jobs, redis, rag, checkpointer):
    def build(models: RoleModels) -> Worker:
        graph = build_graph(models, rag, checkpointer, ReportStore(redis))
        app.state.graph = graph
        return Worker(jobs, graph, concurrency=1)

    return build


@pytest.fixture
async def client(redis, jobs):
    app.state.jobs = jobs
    app.state.reports = ReportStore(redis)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


async def drain(worker: Worker, jobs: JobStore) -> None:
    while (item := await jobs.next_item(timeout_s=1)) is not None:
        await worker.process(item)


async def submit(client: AsyncClient, request: str, **extra: Any) -> dict[str, Any]:
    response = await client.post("/tasks", json={"solicitud": request, **extra})
    assert response.status_code == 202, response.text
    return response.json()
