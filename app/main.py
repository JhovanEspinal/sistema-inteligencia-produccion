import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from langgraph.graph.state import CompiledStateGraph
from redis.exceptions import RedisError

from app.graph.state import ApprovalDecision, conversation_turns
from app.jobs import ConversationBusy, JobStore, ReportStore
from app.logging_setup import configure_logging
from app.runtime import open_runtime
from app.schemas import (
    CONVERSATION_ID_PATTERN,
    ConversationTurn,
    ConversationView,
    JobRecord,
    JobReport,
    JobStatus,
    QueueItem,
    TaskAccepted,
    TaskRequest,
)
from app.settings import get_settings
from app.worker import Worker

log = logging.getLogger("sistema")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    async with open_runtime(settings) as runtime:
        app.state.jobs = runtime.jobs
        app.state.reports = runtime.reports
        app.state.graph = runtime.graph
        worker_task = None
        if settings.run_worker_in_api:
            worker_task = asyncio.create_task(Worker(runtime.jobs, runtime.graph, settings.worker_concurrency).run())
        try:
            yield
        finally:
            if worker_task is not None:
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker_task


app = FastAPI(
    title="Sistema Intelligence",
    description=(
        "Atiende consultas sobre productos con un equipo de agentes: un supervisor delega en un "
        "investigador (catálogo de reseñas y base documental con RAG híbrido) y un analista, valida "
        "los resultados y redacta una respuesta con fuentes. Las tareas se encolan en Redis y se "
        "consultan por polling; publicar un informe requiere aprobación humana."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def jobs_from(request: Request) -> JobStore:
    return request.app.state.jobs


def reports_from(request: Request) -> ReportStore:
    return request.app.state.reports


def graph_from(request: Request) -> CompiledStateGraph:
    return request.app.state.graph


Jobs = Annotated[JobStore, Depends(jobs_from)]
Reports = Annotated[ReportStore, Depends(reports_from)]
Graph = Annotated[CompiledStateGraph, Depends(graph_from)]


async def existing_job(job_id: str, jobs: JobStore) -> JobRecord:
    record = await jobs.get(job_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe el trabajo {job_id}")
    return record


@app.post("/tasks", status_code=status.HTTP_202_ACCEPTED, tags=["tareas"])
async def create_task(body: TaskRequest, jobs: Jobs) -> TaskAccepted:
    try:
        record = await jobs.create(body.solicitud, body.publicar, body.conversacion_id)
    except ConversationBusy as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "La conversación tiene un trabajo en curso o esperando aprobación"
        ) from exc
    log.info("Trabajo %s encolado (%d caracteres, publicar=%s)", record.job_id, len(body.solicitud), body.publicar)
    return TaskAccepted(
        job_id=record.job_id,
        conversacion_id=record.conversacion_id,
        estado=record.estado,
        consultar_en=f"/tasks/{record.job_id}",
    )


@app.get("/tasks/{job_id}", tags=["tareas"])
async def get_task(job_id: str, jobs: Jobs) -> JobRecord:
    return await existing_job(job_id, jobs)


@app.post("/tasks/{job_id}/approve", status_code=status.HTTP_202_ACCEPTED, tags=["tareas"])
async def approve_task(job_id: str, decision: ApprovalDecision, jobs: Jobs) -> JobRecord:
    record = await existing_job(job_id, jobs)
    if record.estado != JobStatus.WAITING_APPROVAL:
        raise HTTPException(status.HTTP_409_CONFLICT, f"El trabajo no espera aprobación (estado {record.estado})")
    if not await jobs.claim_approval(job_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Ya se registró una decisión para este trabajo")
    record = await jobs.update(record, estado=JobStatus.PENDING, aprobacion=decision)
    await jobs.enqueue(QueueItem(job_id=job_id, tipo="resume", decision=decision))
    log.info("Trabajo %s: decisión de %s (aprobado=%s)", job_id, decision.revisor, decision.aprobado)
    return record


@app.get("/conversations/{conversation_id}", tags=["conversaciones"])
async def get_conversation(
    conversation_id: Annotated[str, Path(pattern=CONVERSATION_ID_PATTERN)], graph: Graph
) -> ConversationView:
    snapshot = await graph.aget_state({"configurable": {"thread_id": conversation_id}})
    if not snapshot.values:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No existe la conversación {conversation_id}")
    turns = [
        ConversationTurn(pregunta=question, respuesta=answer)
        for question, answer in conversation_turns(snapshot.values["messages"])
    ]
    return ConversationView(conversacion_id=conversation_id, turnos=turns)


@app.get("/reports/{job_id}", tags=["informes"])
async def get_report(job_id: str, reports: Reports) -> JobReport:
    report = await reports.get(job_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"El trabajo {job_id} no tiene un informe publicado")
    return report


@app.get("/health", tags=["operación"])
async def health(jobs: Jobs) -> dict[str, str]:
    try:
        await jobs.redis.ping()
    except RedisError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Redis no responde") from exc
    return {"estado": "ok", "redis": "ok"}
