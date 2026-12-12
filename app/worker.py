import asyncio
import logging
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from langsmith import traceable
from redis.exceptions import RedisError

from app.graph.hitl import resume_with
from app.graph.state import current_turn, turn_contributions
from app.jobs import JobStore
from app.logging_setup import configure_logging
from app.observability import job_config
from app.schemas import TERMINAL_STATUSES, JobRecord, JobStatus, QueueItem
from app.settings import get_settings

log = logging.getLogger("sistema")

QUEUE_POLL_TIMEOUT_S = 5
REDIS_RETRY_DELAY_S = 5
MAX_ERROR_CHARS = 500

GraphInput = dict[str, Any] | Command


def graph_input(record: JobRecord, item: QueueItem) -> GraphInput:
    if item.tipo == "resume" and item.decision is not None:
        return resume_with(item.decision)
    return {"messages": [HumanMessage(record.solicitud)], "publish_requested": record.publicar}


def outcome(snapshot: StateSnapshot) -> dict[str, Any]:
    values = snapshot.values
    trail = [f"[{item.agente}] {item.detalle}" for item in turn_contributions(values)] if values else []
    common = {"respuesta": values.get("final_answer"), "fuentes": values.get("sources", []), "delegacion": trail}
    if snapshot.interrupts:
        return {**common, "estado": JobStatus.WAITING_APPROVAL, "aprobacion_pendiente": snapshot.interrupts[0].value}
    return {
        **common,
        "estado": JobStatus.DONE,
        "publicado": bool(values.get("published")),
        "aprobacion": values.get("approval"),
    }


def without_graph(inputs: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in inputs.items() if key != "graph"}


@traceable(name="trabajo_sistema", run_type="chain", process_inputs=without_graph)
async def execute(graph: CompiledStateGraph, payload: GraphInput, config: dict[str, Any]) -> dict[str, Any]:
    return await graph.ainvoke(payload, config)


class Worker:
    def __init__(self, jobs: JobStore, graph: CompiledStateGraph, concurrency: int):
        self.jobs = jobs
        self.graph = graph
        self.concurrency = concurrency

    async def run(self) -> None:
        log.info("Worker iniciado con %d tareas concurrentes", self.concurrency)
        async with asyncio.TaskGroup() as group:
            for _ in range(self.concurrency):
                group.create_task(self.consume())

    async def consume(self) -> None:
        while True:
            try:
                item = await self.jobs.next_item(QUEUE_POLL_TIMEOUT_S)
                if item is not None:
                    await self.process(item)
            except RedisError:
                log.exception("Redis no respondió: el worker reintenta en %d s", REDIS_RETRY_DELAY_S)
                await asyncio.sleep(REDIS_RETRY_DELAY_S)

    async def process(self, item: QueueItem) -> JobRecord | None:
        record = await self.jobs.get(item.job_id)
        if record is None:
            log.warning("El trabajo %s ya no existe en Redis: se descarta", item.job_id)
            return None
        record = await self.jobs.update(record, estado=JobStatus.RUNNING, aprobacion_pendiente=None)
        config = job_config(record.job_id, record.conversacion_id, record.publicar)
        log.info("Trabajo %s: %s", record.job_id, "reanudado" if item.tipo == "resume" else "iniciado")
        try:
            await execute(self.graph, graph_input(record, item), config)
            snapshot = await self.graph.aget_state(config)
        except Exception as exc:
            log.exception("Trabajo %s falló", record.job_id)
            error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
            record = await self.jobs.update(record, estado=JobStatus.FAILED, error=error)
        else:
            record = await self.jobs.update(record, **outcome(snapshot))
            log.info("Trabajo %s: %s (turno %d)", record.job_id, record.estado, current_turn(snapshot.values))
        if record.estado in TERMINAL_STATUSES:
            await self.jobs.release_conversation(record)
        return record


async def main() -> None:
    from app.runtime import open_runtime

    configure_logging()
    settings = get_settings()
    async with open_runtime(settings) as runtime:
        await Worker(runtime.jobs, runtime.graph, settings.worker_concurrency).run()


if __name__ == "__main__":
    asyncio.run(main())
